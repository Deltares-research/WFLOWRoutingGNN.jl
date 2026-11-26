This document serves as an archive of experiments, listing evaluation metrics and some basic diagnoses and hypotheses of each experiment.

Experiment configs live under `experiments/`. Newest at the top.

---

# PROPOSED

> **✔✔ HEADWATER `river_h` — SOLVED at source by lowering `mb_K_min_dt`, SMALL *and* FULL domain
> (E17→E25, refined 2026-11-04).** The arc: E17 refuted *raising* the K-floor and E19/E20 found the
> residual-cap knee (`mb_residual_bound = 6.0`, small-domain river_h NSE 0.230 → 0.9934), but E20/E21
> left a headwater tail of over-predicting nodes with the **negative** cap saturated. A model-free
> backbone-demand estimator traced this to the `K`-floor clamping 67–69 % of nodes *up* (forcing
> the backbone to over-store). **E22 confirmed LOWERING `mb_K_min_dt` fixes it at the source** on
> sava_small (`0.05 → 0.01` repairs all five pathological nodes, `frac_cap_neg` 0.045 → 0.0003),
> **E23 confirmed it SCALES to the full 8235-node domain** (`0.05 → 0.01`, river_h NSE 0.577 → 0.857),
> and **E25 refined the full-domain floor to `0.002`** (estimator-sized knee) — lifting the per-node
> river_h NSE **mean 0.465 → 0.718, p10 0.475 → 0.563, frac < 0 4.5 % → 1.03 %** and collapsing the
> three named floored survivors (node 2614 hNSE −3.99 → 0.98, 4685 −1.68 → 0.82, 5527 −19.85 → 0.90),
> with `frac_cap_neg` 0.015 → 0.0013 and the over-drain guardrail clean throughout (`frac_cap_pos` 0,
> q KGE / `rho_max` unchanged). **The headwater problem is closed on both domains.**
>
> **Current working base — small: `mb_K_min_dt = 0.01`, `mb_residual_bound = 6.0`; full:
> `mb_K_min_dt = 0.002`, `mb_residual_bound = 8.0`**, `mb_sigma_h_floor = 2.5`. (E17's refutation
> only applied to *raising* the floor; *lowering* it is a pure gain at both scales.)
>
> **→ NEXT (optional cleanup, no longer blocking).** (a) **Bound re-reduction A/B on the full
> domain** — E23/E25 held bound at 8.0 as a control; with the floor fix in place the negative cap is
> now used on only 0.13 % of steps (E25 `frac_cap_neg` 0.0013), so dropping full-domain bound 8.0 →
> ~6.0 (matching the small base) should be a free simplification. (b) **Promote the 150-ep short
> curriculum (E24) to the full domain** after re-checking deep-horizon stability on the 8235-node
> graph. (c) One residual outlier remains (min node NSE −155 at E25, 1 % of nodes < 0) — far smaller
> than E21's tail, but worth a per-node look if it clusters.
>
> **✔ E25 (DONE, 2026-11-04) — the `0.002` floor refinement landed exactly as the estimator
> predicted.** See COMPLETED. Adopted as the full-domain base.
>
> **✔ E26 (DONE, 2026-11-03) — pure-backbone ablation quantifies what the residual buys.** See
> COMPLETED. Stability is 100 % physics (`backbone_rho_max` identical with/without residual on both
> domains); the residual's job is river_h (median NSE 0.0525 → 0.857 full, 0.565 → 0.997 small) plus
> q-peaks at scale (peak_ratio 0.573 → 1.008 full) — and its value grows sharply with difficulty.
>
> **Deprioritised — asymmetric residual (TODO §3k).** The floor fix **SUBSTITUTES** for the
> asymmetric redesign at both scales (`frac_cap_neg` collapsed, `frac_cap_pos` already 0, so no
> one-sided tail remains to chase). Keep §3k queued only as a fallback.
>
> **Pre-E20 working base (superseded): `mb_residual_bound = 1.0`**; `mb_K_min_dt = 0.05`,
> `mb_sigma_h_floor = 2.5` confirmed optimal.
>
> **⚠ Loss/curriculum audit (2026-10-29, from the E19 training curves) — NOT an action item, a
> standing finding.** The q-beats-h pattern is **structural, not a loss defect**: h is the
> carried state advanced by a *contracting* (smoothing) backbone, while q is the out-of-loop
> continuity readout pinned by `dS/dt` + the known lateral forcing (level biases cancel) — so
> "derived q" is *easier* than "directly predicted h". The h-channel already **dominates** the
> composite gradient (normalized `val_h_1step ≈ 5.15` vs `val_q_1step ≈ 0.015`, `h_loss_weight`
> = 1.0, μ already divided out), so up-weighting h is pointless and E17's σ_h test (an h-loss
> reweight) confirmed reweighting is **inert**. The validation objectives also **bottom out in
> curriculum phase 1 (~ep45)** and gain **0 %** over epochs 51–300 — the long-rollout phases buy
> *stability*, not 1-step accuracy. Conclusion: do **not** touch the loss for h; the schedule is
> likely over-long (a shortening probe could cut compute at ~no accuracy cost) but that is a
> compute question, not an h-skill lever. The only thing that has ever moved h is the cap.
> **✔ RESOLVED (E24, 2026-11-01):** the over-long diagnosis is confirmed — a fixed-budget curriculum
> sweep shows the 300-ep schedule halves to **150 ep at identical skill** (and the deep rollout
> phases drop to max-4 for free; only *stability* was ever at stake, and even that is supplied by the
> backbone, not the curriculum). New small-domain schedule: the **150-ep short ladder**.

>
> **✔✔ THE `river_h` BINDING FAILURE IS RESOLVED (E15, 2026-10-25).** The
> `muskingum_continuity` B/C-hybrid formulation — carried storage `h` advanced by a
> contracting reservoir backbone, `q` as an out-of-loop exact continuity readout — delivers
> the **first positive `river_h` NSE in the entire E-series** (spatial-median +0.22 vs the
> theta base's ≈ −112) with genuine dynamic range (per-gauge std ratio ~1.2–1.5 vs theta
> 4–5), the best-ever q (pooled KGE 0.9963), a **finite** past-horizon rollout
> (`fixed_val_rmse` 0.44 where theta is NaN), `frac_gt2 → 0` (the chronic over-shoot is
> gone), `volume_pbias` 16 % (vs 255–400 %), and `rollout_contraction` ρ̂ = 0.33 < 1. This
> closes the item-1/item-2 MB-reformulation work that scaling/floor/schedule knobs
> (E11–E13b) never could.
>
> **Working base (updated after E15): `mb_formulation = "muskingum_continuity"`,
> `mb_residual_bound = 0.5`**, on top of `rollout_grad = pushforward`, `tf_weight = 0`, MSE,
> q≥0 floor, the new distribution/physics-aware feature scaling (log1p skewed statics +
> area-normalised inwater + `log1p(upstream_area)`), per-node (μ_i,σ_i) normalization,
> σ floors `mb_sigma_h_floor = 2.5` / `mb_sigma_q_floor = 0.002`, LR `lr_start ≈ 2.58e-4`,
> `grad_clip = 10`, 8×64/mlp2, `[1,2,4,6,8,10] × 50`. (`mb_theta` is now inert — it applies
> only to the retired `theta_kinematic_wave` arm.)
>
> **✔ Queued items (A) and (B) are now DONE.** (A) **E16** (5-seed small-Sava confirmation,
> 2026-10-26) reproduced the hybrid tightly across seeds and across LR — robust. (B) **E18**
> (single-seed full `sava_v081`, 2026-10-26) proved the hybrid **trains stably at full domain**
> (8235 nodes / 585-hop) where the theta base provably diverged: ρ̂ = 0.49 < 1, finite rollout,
> `frac_gt2` 0.16, `volume_pbias` 3.8 %, `backbone_rho_max` 0.845 < 1, pooled q KGE 0.923 — in
> 16.9 h. **The structural-stability claim scales.** (C) the **headwater-depth attack** is now
> the clear sole remaining frontier, and E16+E18 sharpened its mechanism (below).
>
> **Still OWED — the real open work (reordered after E16/E18):**
> 1. **Headwater `river_h` — E17→E20 found & closed the lever: `mb_residual_bound = 6.0` (NOT the
>    K floor).** The pre-registered K-floor fix was **refuted** — raising `mb_K_min_dt` above 0.05
>    makes the backbone over-store *worse* and is catastrophic (h-NSE → −10⁴, q collapses). Keep
>    K = 0.05. The binding constraint was the one-sided residual cap: sweeping it lifted river_h
>    NSE **0.230 → 0.9934** (knee at 6.0, E20) with q unchanged/better. `mb_sigma_h_floor` was
>    inert. **New working base: `mb_residual_bound = 6.0`.** OPEN: (a) promote the bound = 6.0 base
>    to a single-seed full `sava_v081` confirm (as E18) to check the headwater gain scales;
>    (b) **asymmetric residual** (small +, large − headroom, data-set from the model-free
>    backbone-demand estimator) to close the remaining node-21-class deep-recession tail that no
>    sane symmetric bound covers. (Supporting plots: `e16_hq_ratio_diagnosis.png`,
>    `e18_hq_ratio_diagnosis.png` in each run's output dir.)
> 2. **The nonlinear encoder-input normalization lever is CLOSED (E15 feature 2).**
>    zscore/log1p/asinh on `river_inwater` were indistinguishable within each formulation
>    (hybrid river_h_nse 0.2233/0.2235/0.2267; backbone & residual byte-identical). Do not
>    pursue encoder-input pre-transforms.
> 3. **Full-length A/B of the R5b inwater fix** (`mb_inwater_unscale` on/off, 300 ep, several
>    seeds) is still owed before relying on the fixed layer for the theta arm — though the
>    hybrid supersedes theta, so this is now low priority.
> 4. **Engineering:** gate `peak_stats` on `loss_type == :huber || peak_lambda > 0` (drops
>    the E10 `peak_delta = 1000` workaround) if peak-weighting is ever revisited.
>
> ---
>
> **Superseded working base (E12b/E13b era, kept for provenance):** pushforward + q≥0 floor +
> `mb_theta = 1` + the feature scaling + per-node σ + σ floors + retuned LR, on the
> `theta_kinematic_wave` formulation. That base left `river_h` degenerate (downstream h
> explodes to 12–72 m vs truth 2.84, headwater over-disperses) — the failure the E15 hybrid
> now fixes. E12b hardened the σ/clamp confound (TODO §1b DONE) and E13b closed the
> curriculum-schedule lever (depth is orthogonal to the binding failures); both remain valid
> negative results, now subsumed by the formulation change.

---

# E25 MODEL-PERFORMANCE DIAGNOSTICS (full-domain, post-hoc analysis)

Post-hoc analysis of the adopted full-domain base **E25** (`sava_v081`, `muskingum_continuity`,
`mb_K_min_dt = 0.002`, `mb_residual_bound = 8.0`). All numbers are from the single continuous
autoregressive free rollout (`*_pred.nc`, no teacher forcing, no resets). Generating scripts
are noted per subsection.

## 1. Test vs validation generalization
The model generalizes cleanly to the unseen **test** period (last 10%, ~3.1 yr, 2002-11→2005-12),
generated post-hoc since only train+val were produced during training.

| metric | val | test |
|---|---|---|
| river_q median per-cell NSE | 0.985 | **0.989** |
| nodes with NSE < 0 | 0.12 % | **0.12 %** (10/8235) |
| pooled KGE (r, β) | ≥0.952 | **0.960** (0.97, 1.00) |
| high-flow bias (top percentile) | −18.7 % | −14.2 % |
| mass-balance volume bias | −3.04 % | −3.40 % |

Rollout is stable over the full horizon in both splits (windowed NSE flat, no lead-time decay);
window-to-window swings are **seasonal, not drift**. No surprises in test.
*Scripts: `test_vs_val_summary.jl`, `skill_vs_rollout_time.jl`.*

## 2. Mass balance
- **Necessity:** the `mb_sweep` small-domain ablation (identical config, `enforce_mass_balance`
  true vs false) shows MB-off **diverges to Float32 overflow within ~3 months** of free rollout
  (exceeds 2× true max Q by day 92, non-finite by month ~8), while MB-on stays bounded over the
  full 5.2 yr. The hard constraint is what makes multi-year rollouts possible. *(`mb_necessity_demo.jl`)*
- **Closure (E25):** total stored water V(t)=Σ hᵢwᵢlᵢ tracks truth with **NSE 0.93, r 0.97,
  volume bias −3.0 %**, and storage drift of only **+0.37 % over 6.2 yr** — the budget closes, no
  leak/accumulation as the rollout ages. The −3 % bias is the volumetric signature of high-flow
  under-prediction (ΔV dips most negative at flood crests). *(`mass_balance_figure.jl`)*

## 3. Flow regimes — error is concentrated in high flows / peaks
Decomposition of the pooled time-averaged error by true-flow band:
- **Upper 20 % of flows → ~52 % of MAE, ~65 % of MSE**; top 1 % → 18.7 % of MSE (19× its time share).
- Median % error: **peaks ~31 %, high flow ~26 %, monthly-mean ~3 %** — the model gets the
  water balance right but mistimes/mis-scales flood peaks (daily error averages out monthly).
- Peak error is **inherited (advected), not locally injected** (~9 % local share at the outlet).
- Low-flow % error is high but is a **denominator artifact** (small absolute error ÷ near-zero
  recession flow), not a real skill loss.
*Scripts: `skill_vs_flow_magnitude.jl`, `error_mass_by_flow_band`, `subcatch_mainstem_regimes.jl`.*

## 4. Subcatchment scale
- **Error accumulation is area-dominated, not confluence-dominated**: partial Spearman of outlet
  error vs area|#merges = 0.79 (full) / 0.69 (small); vs #merges|area ≈ −0.1 (collapses).
  *(`subcatch_error_vs_topology.jl`)*
- **Generate→transport crossover at ~1–3000 km²**: below it the model *generates* error locally
  (local share ≈ 1, all headwaters); above it error is *inherited*. Holds for high/peak/monthly;
  **low flow stays locally generated to ~10,000 km²** (little water transported at base flow).
  *(`subcatch_error_size_distribution.jl`, `subcatch_size_composition_regimes.jl`)*
- **Relative RMSE is roughly scale-independent (~19–41 %)** — absolute-RMSE growth downstream is
  purely a flow-magnitude artifact. *(`subcatch_size_rmse_nse.jl`)*
- **Peak timing is excellent and scale-robust**: median lag 0 d, 67 % exact, 95 % within ±1 d,
  98 % detection; mild late bias; degrades only to ±1 d at the largest rivers. The peak weakness
  is **magnitude, not timing**. *(`peak_timing_analysis.jl`)*

## 5. KGE components (the "why")
- **β ≈ 1.000 at every scale** → water balance is essentially perfect (MB working); downstream
  skill loss is **not bias**.
- **α (variability ratio) is the problem**: for discharge α falls monotonically downstream
  (0.99→0.92) — progressive peak-amplitude damping as error accumulates.
- **Water level has a two-mechanism, inverted-U skill vs scale**, confirmed by α:
  - *Headwaters (mechanism 1):* stage is **over-dispersed at crests (α_h up to 1.64)** while
    discharge is near-perfect (α_q≈0.97, β_q≈0.98) — the model's state is too variable but MB
    pins the **flux**, so the excess variance surfaces only in the rating-derived **stage**.
  - *Large catchments (mechanism 2):* **both q and h degrade together** (α, r, β all < 1;
    β↓0.73–0.77) — shared advective accumulation + emerging crest-volume bias + timing decorrelation.
  - The two arms **cross at ~3000–9000 km²**, where water-level KGE is best (the inverted-U).
    Discharge has no U because MB eliminates the headwater arm, leaving only the downstream decline.
*Scripts: `subcatch_size_rmse_nse.jl` (`--qvar river_h`), `subcatch_regime_skill.jl`,
`subcatch_regime_size_skill.jl`, `subcatch_regime_size_components.jl`.*

**Actionable implication:** every binding weakness is an **α / high-flow-amplitude** problem
(headwater stage over-dispersion + downstream peak damping), not a water-balance one. A
high-flow / peak-weighted or FHV loss term — pushing α toward 1 at both ends — is the targeted
next lever; timing, stability, and conservation need no work.

---

# COMPLETED

> **★ E27 (2026-11-09) — GNN DEPTH reduction (8 → 3 message-passing layers) is a strong
> speed/accuracy trade: 2.24× faster training at ~flat spatial river_h & q —
> `sava_v081_e27_fulldomain_3layers` (slurm-288834).** Single-seed, single-variable A/B vs E25
> (the adopted full-domain base): `nlayers 8 → 3`, everything else frozen (floor 0.002, bound 8.0,
> width 64, E25 as-run LR). The question was how much accuracy a shallower, cheaper processor costs.
>
> | metric | E25 (8 layers) | **E27 (3 layers)** |
> |------|------|------|
> | **training wall-clock** | 14.84 h (213.6 s/it) | **6.62 h (95.38 s/it)** |
> | **per-iter cost ratio** | 1.00 | **0.447 (2.24× faster)** |
> | spatial-median river_h NSE | 0.868 | 0.862 |
> | per-node river_h NSE — mean | 0.718 | 0.678 |
> | per-node river_h NSE — p10 / median | 0.563 / 0.867 | 0.559 / 0.862 |
> | frac of nodes river_h NSE < 0 | 1.03 % | 1.07 % |
> | q pooled KGE | 0.952 | 0.948 |
> | q peak_ratio | 0.989 | 1.008 |
> | per-node q NSE median / p10 | — / — | 0.9865 / 0.893 |
> | `backbone_rho_max` | 0.8455 | **0.8455** |
> | `frac_cap_neg` / `frac_cap_pos` | 0.0013 / 0.0 | 0.0012 / 0.0 |
> | volume_pbias | −3.04 % | −0.50 % |
> | **fixed-30d RMSE** | **69.9** | **78.1 (+12 %)** |
> | fixed-30d highflow RMSE | 68.2 | **84.9 (+24 %)** |
> | fixed-30d final_peak_ratio (frac_gt2) | — (0) | 1.73 (0) |
>
> **The per-iter cost drops to 0.447× (2.24× faster), almost exactly the predicted ~3/8 processor
> scaling plus fixed encode/decode/backbone-solve overhead — and the spatial skill barely moves.**
> Spatial-median river_h NSE falls only 0.868 → 0.862 (within seed noise), the per-node tail is
> essentially unchanged (mean 0.718 → 0.678, p10 0.563 → 0.559, frac < 0 1.03 % → 1.07 %), and q is
> untouched (KGE 0.948, peak_ratio 1.008, per-node q NSE median 0.9865). **Stability is identical**
> — `backbone_rho_max` = 0.8455 to the digit (the parameter-free backbone sets stability, not GNN
> depth, exactly as E24/E26 established), `frac_gt2` stays 0, and the cap usage is unchanged.
>
> **The one real cost is deep-horizon rollout accuracy.** The 30-day fixed-horizon RMSE rises 69.9 →
> 78.1 (+12 %), the high-flow RMSE 68.2 → 84.9 (+24 %), and the final peak_ratio drifts to 1.73 —
> the signature of the **smaller 3-hop receptive field under-correcting over long rollouts** (each
> step a node gathers context from 3 upstream hops instead of 8). 1-step and spatial skill hold; only
> the compounding deep-horizon correction degrades, and even then it never destabilises (frac_gt2 0).
>
> **Decision.** 3 layers is a strong default when wall-clock matters — **2.24× faster at ~flat
> spatial river_h & q**, paying only a ~12–24 % deep-horizon RMSE premium. Keep 8 layers when
> deep-horizon peak timing is the priority. If a middle ground is wanted, a **4–5 layer** intermediate
> is the next probe to recover the fixed-horizon gap at < 8-layer cost.

> **★★ E25 (2026-11-04) — the full-domain `mb_K_min_dt` floor refined to 0.002; the residual tail
> predicted by the model-free estimator is cleaned out — `sava_v081_e25_fulldomain_kmin002`
> (slurm-286487).** Single-seed, single-variable A/B vs E23: `mb_K_min_dt 0.01 → 0.002`, everything
> else frozen (bound 8.0, E23 as-run LR). The estimator on the E23 prep had sized the knee at exactly
> 0.002 (floored-set median neg-|demand|p99 −43 %, 461 nodes materially helped, 100 % floored-at-0.01,
> zero collateral, over-drain inert). The retrain confirms it.
>
> | metric | E23 (floor 0.01) | **E25 (floor 0.002)** |
> |------|------|------|
> | spatial-median river_h NSE | 0.857 | **0.868** |
> | per-node river_h NSE — mean | 0.465 | **0.718** |
> | per-node river_h NSE — p10 | 0.475 | **0.563** |
> | per-node river_h NSE — p25 / median | — / 0.858 | 0.735 / 0.867 |
> | per-node river_h NSE — p90 / max | 0.978 / — | 0.979 / 0.997 |
> | frac of nodes with NSE < 0 | 4.5 % | **1.03 %** |
> | per-node river_h NSE — min | −63.8 | −155.3 |
> | `frac_cap_neg` (neg-cap saturation) | 0.015 | **0.0013** |
> | `frac_cap_pos` (over-drain guard) | 0.0 | **0.0** |
> | fixed-30d RMSE | 70.4 | **69.9** |
> | q pooled KGE | 0.952 | 0.952 |
> | q peak_ratio | 1.008 | 0.989 |
> | volume_pbias | −3.13 % | −3.04 % |
> | `backbone_rho_max` | 0.8455 | 0.8455 |
>
> **The tail lifts, the aggregate barely moves — exactly the expected signature of a targeted
> floor fix.** Spatial-median river_h NSE only nudges 0.857 → 0.868 (most nodes were already fine),
> but the *per-node tail* is transformed: mean 0.465 → **0.718** (+0.25), p10 0.475 → 0.563, and the
> fraction of nodes with NSE < 0 drops **4.5 % → 1.03 %** (4.4× fewer bad nodes). The three named
> floored-survivor nodes the estimator flagged **collapse to excellent** (per-node river_h NSE, read
> from the validation NetCDF via the prep grid map): node **2614 −3.99 → 0.98**, **4685 −1.68 →
> 0.82**, **5527 −19.85 → 0.90** (control node 21, unfloored, 0.923 → 0.956 — benign). `frac_cap_neg`
> collapses another 11× (0.015 → 0.0013 — the negative cap is now essentially unused), and the
> **over-drain failure mode again never materialises** (`frac_cap_pos` = 0, `volume_pbias`
> −3.13 → −3.04 %), confirming the estimator's "lowering K is a pure gain" prediction a second time.
> q is untouched (pure continuity readout: KGE 0.952 flat, peak_ratio 0.989), fixed-horizon RMSE
> improves slightly, and `backbone_rho_max` is identical at 0.8455 (the floor never reaches the
> large-K nodes that set stability). One worse single outlier remains (min −155 vs −63.8) but overall
> the tail is hugely lifted. **ADOPT `mb_K_min_dt = 0.002` as the full-domain base.**

> **★ E26 (2026-11-03) — PURE-BACKBONE ablation (`mb_residual_bound = 0`): what the learned
> residual actually buys, and how its value scales with domain difficulty —
> `sava_small_v081_e26_backbone_only` (small, local) + `sava_v081_e26_backbone_only` (full,
> slurm-286118).** Both runs clone the adopted hybrid base (small: E24/E22, bound 6.0; full: E23,
> bound 8.0) and set `mb_residual_bound = 0.0`, which makes the decoder term `ρ_max·tanh(Δ) ≡ 0`
> — the GNN output is multiplied by zero, the gradient to every learned parameter is identically
> zero, so the prediction is the **bare implicit-Euler reservoir cascade + exact-continuity q
> readout + non-learned q≥0 / depth≥0 floors**, with NO learned correction (`epochs = 1`,
> strategy `[1]/[1]`, just to materialise a checkpoint; `residual_saturation` metrics are
> meaningless at bound 0 — decoder at random init, ×0).
>
> | metric | **small** backbone | small hybrid (E24) | **full** backbone | full hybrid (E23) |
> |------|------|------|------|------|
> | spatial-median river_h NSE | 0.565 | **0.997** | **0.0525** | **0.857** |
> | per-node river_h NSE — median | 0.565 | — | 0.052 | 0.858 |
> | per-node river_h NSE — p90 / max | 0.663 / 0.784 | — | 0.389 / 0.916 | 0.978 / — |
> | per-node river_h NSE — min / mean | −19.9 / — | — | −607.5 / −1.52 | −63.8 / +0.465 |
> | frac of nodes river_h NSE < 0 | 6.8 % | — | **45.4 %** | 4.5 % |
> | pooled q KGE | 0.9963 | 0.9989 | 0.8605 | 0.952 |
> | q peak_ratio | 0.861 | — | **0.573** | 1.008 |
> | per-node q NSE median / frac<0 | 0.9997 / — | — | 0.980 / 0 % | — |
> | `backbone_rho_max` | 0.5585 | 0.5585 | 0.8455 | 0.8455 |
> | `rollout_contraction` | 0.082 | — | 0.104 | — |
> | `volume_pbias` | 1.65 % | — | 2.90 % | −3.13 % |
>
> **Three clean conclusions.** (1) **Stability is 100 % physics, both domains.** `backbone_rho_max`
> is *identical* with and without the residual (0.5585 small, 0.8455 full — same operator `P`), and
> the free rollout is strongly contractive (ρ̂ 0.08 / 0.10). This nails the E24 insight: the
> contracting backbone — not the curriculum, not the residual — supplies rollout stability. (2)
> **q is mostly physics on the easy domain, but peaks need the residual at scale.** On the small
> domain q is essentially all physics (KGE 0.9963 ≈ 0.9989); on the full domain the backbone still
> gets q median-NSE 0.98 for free, but its `peak_ratio` collapses to **0.573** — it badly
> under-predicts discharge peaks basin-wide, and the residual recovers that (0.573 → 1.008). (3)
> **river_h is the residual's real job, and that job GROWS with difficulty.** The learned correction
> lifts median river_h NSE **0.565 → 0.997 on the small domain**, but **0.0525 → 0.857 on the full
> domain**, where the bare backbone is near-useless for depth (45 % of nodes NSE < 0, mean −1.52,
> min −607) because it massively over-stores the floored flashy headwaters — exactly the tail E23's
> residual corrects. **Synthesis:** the physics backbone gives free stability + a solid base q
> signal; the GNN residual exists to fix depth (everywhere) and q-peaks (at scale), and its value
> scales sharply with domain difficulty. (Not a candidate base — a mechanistic ablation.)

> **★★ E23 (2026-11-02) — the `mb_K_min_dt` floor fix SCALES to the full 8235-node domain; the
> headwater `river_h` problem is CLOSED — `sava_v081_e23_fulldomain_kmin01`.** Single-seed,
> single-variable A/B vs E21: `mb_K_min_dt 0.05 → 0.01`, everything else frozen (bound held at 8.0
> as the control, E21 as-run autotuned LR reused verbatim). The small-domain E22 win reproduces at
> full scale, decisively.
>
> | metric | E21 (floor 0.05) | **E23 (floor 0.01)** |
> |------|------|------|
> | spatial-median river_h NSE | 0.577 | **0.857** |
> | per-node river_h NSE — p10 | −19.3 | **+0.475** |
> | per-node river_h NSE — mean | −28.65 | **+0.465** |
> | per-node river_h NSE — p90 | 0.958 | 0.978 |
> | frac of nodes with NSE < 0 | 37.9 % | **4.5 %** |
> | **frac of nodes at the K-floor** | **66.9 %** | **8.3 %** |
> | `frac_cap_neg` (neg-cap saturation) | 0.106 | **0.015** |
> | `frac_cap_pos` (over-drain guard) | 0.0 | **0.0** |
> | fixed-30d RMSE | 87.8 | **70.4** |
> | q pooled KGE | 0.943 | **0.952** |
> | q peak_ratio | 0.871 | **1.008** |
> | volume_pbias | −4.35 % | −3.13 % |
> | `backbone_rho_max` | 0.8455 | 0.8455 |
>
> **The mechanism confirmed at scale.** Lowering the floor drops the fraction of nodes clamped *up*
> from 66.9 % → 8.3 % (backbone median contraction 0.0476 → 0.0329), which is exactly the
> over-storage source the model-free estimator identified. The heavy negative per-node tail that
> dominated E21 **lifts out** (p10 −19.3 → +0.475; mean −28.65 → +0.465; nodes < 0 fall 37.9 % →
> 4.5 %), `frac_cap_neg` collapses 7× (0.106 → 0.015), and every standing metric *improves* in the
> same move: fixed-horizon RMSE −20 %, q KGE up, q peak timing essentially perfect (peak_ratio
> 0.871 → 1.008). **The over-drain failure mode never materialised** — `frac_cap_pos` stays 0 and
> `volume_pbias` actually improves (−4.35 % → −3.13 %), confirming the estimator's prediction that
> lowering `K` is a pure gain. `backbone_rho_max` is untouched (0.8455), so stability is structurally
> unchanged (set by the large-K nodes the floor does not reach). A residual tail remains (min node
> NSE −63.8, 4.5 % of nodes < 0) — an order of magnitude smaller than E21's, a candidate for the
> optional bound-reduction / per-node-cluster follow-ups, not a blocker.
>
> **Full-domain base adopted: `mb_K_min_dt = 0.01`, `mb_residual_bound = 8.0`** (bound-reduction to
> ~6.0 is the next optional cleanup — the negative cap is now used on only 1.5 % of steps).

> **★ E24 (2026-11-01) — curriculum-depth sweep at a FIXED 150-epoch budget confirms the
> schedule was ~2× over-long and the deep rollout phases are nearly free to drop —
> `sava_small_v081_e24_curriculum_sweep`.** 5-cell single-seed box over the *maximum rollout
> horizon* `{10, 6, 4, 2, 1}`, every cell's `durations` summing to 150 (equal compute, varying
> only curriculum shape), frozen E22 base (`mb_K_min_dt = 0.01`, bound 6.0), LR reused verbatim.
> Baseline = the on-disk E22/hps03 ladder (`[1,2,4,6,8,10]`, 50×6 = **300** ep, river_h NSE 0.99736).
>
> | cell | max horizon | steps / durations | river_h NSE | h peak_err | q KGE | fixed-30d RMSE | frac_cap_neg | train s |
> |------|------|------|------|------|------|------|------|------|
> | hps01 | **10** | `[1,2,4,6,8,10]` / `[25×6]` | 0.99736 | 0.0524 | 0.99889 | **0.2162** | 0.000263 | 4334 |
> | hps02 | 6 | `[1,2,4,6]` / `[38,38,37,37]` | 0.99740 | 0.0558 | 0.99889 | 0.2266 | 0.000242 | 3685 |
> | hps03 | 4 | `[1,2,4]` / `[50,50,50]` | 0.99735 | 0.0551 | 0.99889 | 0.2270 | 0.000238 | 3636 |
> | hps04 | 2 | `[1,2]` / `[75,75]` | 0.99677 | 0.0641 | 0.99882 | 0.2275 | 0.000233 | 3350 |
> | hps05 | **1** | `[1]` / `[150]` | **0.98677** | 0.0846 | 0.99894 | 0.2275 | 0.000659 | 2857 |
>
> **Two clean conclusions.** (1) **Halving the budget is free.** The 150-epoch short ladder (hps01)
> *exactly* reproduces the 300-epoch E22/hps03 river_h NSE (0.99736) and *improves* the 30-day
> fixed-horizon RMSE — so the old 300-ep schedule was ~2× over-long, confirming the standing
> "schedule is over-long" audit. (2) **Depth barely matters down to max-4.** river_h NSE is flat at
> 0.9974 from horizon 10 → 4 (and q KGE / stability / peak metrics are flat across *all* cells:
> `backbone_rho_max` = 0.5585 and `peak_ratio_frac_gt2` = 0 everywhere). Skill only breaks at
> **max-1** (no curriculum): river_h NSE drops to 0.9868, peak_err rises 0.052 → 0.085, and
> `frac_cap_neg` jumps ~2.5×. Notably **even pure 1-step training never destabilises the 30-day
> rollout** — the `muskingum_continuity` backbone supplies the rollout stability that the curriculum
> is usually credited with; the curriculum's real (small) contribution is sharpening the deep-horizon
> fixed-RMSE, where the full `[1,2,4,6,8,10]` ladder keeps a consistent ~5 % edge (0.216 vs 0.227).
>
> **Decision.** Adopt the **150-epoch short ladder (hps01)** as the new small-domain schedule — half
> the compute of E22 at identical skill and the best 30-day RMSE. If compute is tight, max-4 (hps03)
> is the shallowest schedule still within noise on river_h NSE (saves a further ~15 %), trading ~5 %
> fixed-horizon RMSE. `max-1` is the confirmed floor — usable but the clear accuracy break-point.
> (Promote the adopted schedule to the full domain only after re-checking deep-horizon stability on
> the 8235-node graph, where the rollout margin may differ.)

> **★ E22 (2026-11-01) — reservoir-floor DOWNWARD sweep: lowering `mb_K_min_dt` FIXES the
> headwater over-prediction at its source — `sava_small_v081_e22_kmin_sweep`.** 3-cell single-seed
> box, `mb_K_min_dt ∈ {0.05, 0.02, 0.01}` at the fixed E20 base (bound 6.0, LR reused verbatim).
> **A decisive, clean win — and the over-drain risk never appeared.**
>
> | `mb_K_min_dt` | river_h NSE | frac_cap_neg | frac_cap_pos | vol_pbias | fixed_val_rmse | pooled q KGE | rho_max |
> |------|------|------|------|------|------|------|------|
> | 0.05 (control) | 0.9933 | 0.0449 | 0.0 | 0.86 % | 0.2505 | 0.99874 | 0.5585 |
> | 0.02 | 0.99722 | 0.0040 | 0.0 | 0.01 % | 0.2204 | 0.99892 | 0.5585 |
> | **0.01** | **0.99736** | **0.00028** | 0.0 | 0.03 % | **0.2140** | 0.99893 | 0.5585 |
>
> The `0.05` cell reproduces E20 bound-6 (NSE 0.9933) as the in-sweep control. Lowering the floor
> **collapses the negative-cap saturation** (`frac_cap_neg` 0.045 → 0.0003, exactly as the
> model-free estimator predicted), while every guardrail stays clean: `frac_cap_pos` is **0.0
> throughout (the over-drain failure mode never materialised)**, `volume_pbias` stays tiny (even
> *improves*), `fixed_val_rmse` falls monotonically, q KGE rises, and `backbone_rho_max` is
> untouched at 0.5585 (stability is structurally safe for lowering `K`, as predicted).
>
> **The five pathological nodes are completely repaired** (per-node river_h NSE, read directly from
> the validation NetCDF; `0.05 → 0.02 → 0.01`):
>
> | node | 0.05 | 0.02 | **0.01** | mean-bias % (0.05 → 0.01) | peak-bias m (0.05 → 0.01) |
> |------|------|------|------|------|------|
> | 21 | −61.6 | −1.12 | **0.946** | +154 → +0.1 | +14.4 → +0.66 |
> | 213 | −0.65 | 0.996 | **0.997** | +15 → −0.1 | +1.39 → +0.08 |
> | 222 | −4.40 | 0.993 | **0.994** | +38 → −0.2 | +2.17 → +0.01 |
> | 250 | −11.5 | 0.921 | **0.994** | +65 → −0.0 | +3.28 → +0.27 |
> | 289 | −0.17 | 0.997 | **0.999** | +13 → +0.0 | +1.16 → +0.04 |
>
> **ADOPT `mb_K_min_dt = 0.01`** (new working base, with bound 6.0). Node 21 is still broken at
> 0.02 (NSE −1.12 — its raw `K/dt` = 0.0097 is still clamped) but fully recovers at 0.01; the
> domain aggregate is tied and all guardrails are clean. The held-out `0.005` cell is **not worth
> running** (the estimator shows it inert — node 21's neg-demand p99 even ticks *up* 4.45 → 4.78).
> No node develops a negative (under-prediction) bias, so the floor fix is a pure gain here.
>
> **IMPLICATION for TODO §3k (asymmetric residual):** on the small domain the floor fix
> **SUBSTITUTES** for the asymmetric redesign — it drives `frac_cap_neg → 0` while `frac_cap_pos`
> was already 0, so there is no longer a one-sided tail to chase. **→ NEXT: promote
> `mb_K_min_dt = 0.01` to the full domain** (E21 showed 66.9 % of full-domain nodes floored and 686
> with the negative cap saturated — the real test of whether this scales). §3k is deprioritised
> pending that full-domain floor test.
>
> **★ E21 (2026-11-01) — full-domain promotion of the wider cap (`mb_residual_bound = 8.0`),
> single seed — `sava_v081_e21_fulldomain_bound8`.** Promotes the E20 knee (re-scaled to 8.0 for
> the ~1.8× heavier full-domain backbone demand, per the model-free estimator) from the 323-node
> small Sava to the full 8235-node `sava_v081`. **A large, unambiguous win over the E18 full-domain
> base (bound 0.5) on every axis — but the full domain is NOT fully resolved by bound 8.**
>
> | metric | E18 (bound 0.5) | **E21 (bound 8.0)** |
> |--------|-----------------|---------------------|
> | river_h NSE (spatial median) | −1.99 | **0.577** |
> | river_h relbias | 0.388 | **0.019** |
> | river_h overpred_freq | 0.596 | 0.390 |
> | river_q NSE (median) | 0.966 | 0.977 |
> | river_q pooled KGE | 0.923 | 0.943 |
> | river_q peak_ratio | 0.628 | **0.871** |
> | fixed-horizon frac_gt2 (past-horizon peak blow-up) | 0.156 | **0.0** |
> | volume_pbias | +3.84 % | −4.35 % |
> | backbone_rho_max | 0.8455 | 0.8455 |
> | best_epoch | 213 | 95 |
>
> The wider cap lifts river_h from catastrophic (NSE −1.99) to usable (0.577), halves the headwater
> peak error, essentially eliminates the h relbias, and — importantly for stability — **kills the
> past-horizon peak blow-up (`frac_gt2` 0.156 → 0), while q improves and convergence more than
> halves (213 → 95 epochs).** Stability clean (`rho_max` 0.8455 < 1, `frac_gt2` 0).
>
> **BUT the headwater gain did NOT fully scale — and the diagnostics say exactly why.** river_h
> median NSE 0.577 ≪ the small-domain 0.9934, and the per-node NSE distribution is bimodal: **p90 =
> 0.958 (most of the domain is excellent) but p10 = −19.3, mean = −28.65 — a heavy negative tail of
> catastrophic nodes.** That tail is the clipped-deep-negative-demand cohort the full-domain
> estimator predicted (full demand p99 ≈ −21, max −581; bound 8 only covers ~p95). Confirmed:
> `frac_cap_neg` mean 0.106, p90 0.294, **686 nodes with the negative cap saturated > 50 % of
> steps**; `frac_cap_pos` is **0.0 on all 8235 nodes** (the positive residual is NEVER used — a
> symmetric bound wastes half its range); **5507/8235 (66.9 %) nodes sit at the `K` floor**, and
> `frac_cap_neg` is 0.156 at-floor vs 0.006 off-floor (**26× — the saturation is entirely in the
> floored nodes**). This is an airtight, full-domain confirmation of the over-storage mechanism:
> the bad tail = `K`-floored channels that over-store, whose deep negative correction the cap clips.
>
> **→ ADOPT bound 8.0 as the full-domain base** (it decisively beats 0.5) **but it is not the
> endpoint.** Both queued tracks are now strongly validated on the full domain: **E22** (lower
> `mb_K_min_dt` — the source fix, targets exactly the 67 % floored nodes) and **TODO §3k asymmetric
> residual** (tiny +, large −; nearly free here since the + side is provably unused). Run **E22
> first** — if the floor fix recovers the tail, the asymmetric redesign may be unneeded.
>
> **★ E20 (2026-10-29) — aggressive residual-bound push: the knee is `mb_residual_bound = 6.0`**
> (4-cell single-seed box, `sava_small_v081_e20_residual_bound_push`). 1-D `mb_residual_bound ∈
> {2.5, 4.0, 6.0, 8.0}` on the frozen E17/E19 base (K=0.05, σ_h=2.5). **river_h NSE finally
> plateaus and q/guardrails stay clean throughout:**
>
> | bound | river_h NSE | h peak_err | pooled q KGE | volume_pbias | frac_cap_neg | fixed peak_ratio |
> |-------|-------------|-----------|--------------|--------------|--------------|------------------|
> | 2.5 | 0.9415 | 0.383 | 0.99817 | 3.18 % | 0.108 | 0.967 |
> | 4.0 | 0.9909 | 0.187 | 0.99858 | 1.52 % | 0.059 | 0.985 |
> | **6.0** | **0.9934** | **0.111** | 0.99871 | 0.77 % | 0.048 | **0.993** |
> | 8.0 | 0.9925 | 0.121 | 0.99877 | 0.51 % | 0.020 | 0.992 |
>
> **Knee at 6.0** per the pre-registered rule: river_h NSE Δ is +0.049 (2.5→4), +0.0025 (4→6,
> already < 0.02 knee threshold), **−0.0009 (6→8)** — and both the headwater `h peak_err` and the
> past-horizon `peak_ratio` are **best at 6.0** then regress at 8.0. **No cliff:** every guardrail
> is monotone-clean (q KGE ↑, q FHV ≈ 0, `frac_gt2` = 0 everywhere, `backbone_rho_max` flat 0.5585
> < 1 — K frozen so the backbone is identical across cells, `fixed_val_rmse` ≈ 0.25 flat). Pushing
> to 8.0 only marginally tidies volume/cap at a slight river_h/peak cost. This closes the
> headwater-attack arc: river_h spatial-median NSE went **0.230 → 0.559 (E17) → 0.880 (E19) →
> 0.9934 (E20)** purely by widening the residual cap. **New working base: `mb_residual_bound = 6.0`.**
>
> **⚠ Analyze-stage recovery (process note).** All 4 cells finished train+infer on the cluster but
> the analyze stage died identically on `IOError: broken pipe (EPIPE)` — root cause was
> `plot_validation_movie`'s FFmpeg subprocess dying on the node, aborting analyze *before*
> `metrics.toml`. Not a model/numerical fault (all `model.jld2`/prep/`output/*.nc` intact). Fixed
> durably by wrapping the `record(...)` call in `src/plot.jl` in try/catch (a diagnostic movie can
> never again block metrics), then regenerated all 4 `metrics.toml` locally on CPU via
> `analyze_run(load_prep → repoint staticmaps → load_model)`.
>
> **⚠ Node-level residual-demand analysis + a data-driven bound estimator (2026-10-29).** Five
> nodes (21, 213, 222, 250, 289) still overpredict `river_h`. They share exactly two traits:
> backbone **K pinned at the floor** (`Ks/dt = 0.05`, can't drain faster) **and** negative residual
> saturation in the top decile — the *only* discriminating variable is `frac_cap_neg` (peak-h-bias
> ↔ `frac_cap_neg` r = 0.56; slope/area/width/flashiness all ≈ 0). The mechanism is the
> node-level restatement of the whole arc: the contracting backbone over-stores during/after sharp
> peaks at small flashy channels already at min-K, and the corrective **negative** residual
> saturates, so h can't be pulled down enough. Because the backbone has **no learned parameters**,
> the required cap is **estimable from data with no training**: the teacher-forced one-step demand
> `h_true_norm[t+1] − backbone_step(h_true[t], I[t+1])` over all val transitions. On sava_small
> (6.1M samples) pooled `|demand|` quantiles are p50 = 0.31, p90 = 2.59, **p95 = 4.42**, p99 = 11.4
> — so the E20 knee (6.0) ≈ **p95 coverage**, exactly where returns flatten. The estimator is
> validated against the trained model it never saw: per-node p99 demand ↔ actual `frac_cap_neg`
> r = 0.70, deep-negative demand ↔ actual peak h-bias r = 0.84.
>
> **→ Architectural follow-up — ASYMMETRIC residual.** The demand is strongly **one-sided**: 56 %
> of corrections are negative, the positive tail **never exceeds ~1.15** (p99 = 0.49) while the
> negative tail reaches −88 (p99 = −14.9). A *symmetric* `ρ_max` therefore wastes ~5 of unused
> positive headroom while under-covering the negative recession tail, and a large symmetric bound
> also hands the decoder spurious positive-h headroom. Replacing `ρ_max·tanh(Δ)` with an
> **asymmetric** residual (small positive ~1–1.5, large negative ~12–15, both data-set from the
> demand quantiles) would cover the real correction far more efficiently and more safely — the
> concrete next lever to close the node-21-class tail (its demand p99 ≈ 35 is beyond any sane
> symmetric bound). Because `ρ_max` is a **per-node normalized** quantity it is far more
> transferable than a physical bound, but the demand distribution is regime-dependent → re-run the
> model-free estimator on the full-domain prep before promoting a bound.

> **★ E19 (2026-10-29) — residual-bound sweep: river_h climbs monotonically, NO plateau yet**
> (3-cell single-seed box, `sava_small_v081_e19_residual_bound`). 1-D `mb_residual_bound ∈
> {1.0, 1.5, 2.0}` on the E17-winner base (K=0.05, σ_h=2.5 frozen; hps01 = E17 hps07 control).
> **Every metric improves monotonically with the cap, with zero regression anywhere:**
> river_h spatial-median NSE **0.559 → 0.767 → 0.880**; pooled q KGE **0.9971 → 0.9976 → 0.9979**
> (best in the series); `volume_pbias` **205 → 138 → 96 %**; `fixed_val_rmse` **0.372 → 0.326 →
> 0.291**; residual `frac_cap_neg` **0.255 → 0.184 → 0.142** (cap opening, decoder effort
> falling); `frac_cap_pos` 0; `frac_gt2` 0; `backbone_rho_max` flat 0.56 < 1; ρ̂ ≈ 0.44 < 1. This
> is the clean "wider cap lets the residual finish absorbing the backbone's intrinsic
> over-storage" picture — NOT decoder-override (q and conservation *improve* with h, they don't
> trade off). **The cap is still 14 % saturated at bound 2.0 and the trend is still rising → the
> knee is unfound**; per the pre-registered rule this is the "still-binding → queue one more
> cell" branch → E20 extends aggressively to {2.5, 4.0, 6.0, 8.0}.
>
> **⚠ Training-curve audit (this run's `losses.csv`).** All validation objectives bottom out in
> curriculum **phase 1 (~ep45)** and gain **0 %** over epochs 51–300 (the steps 2→10 phases,
> 83 % of the budget); the residual bound **shifts the whole floor down** (val_h_1step min
> 5.15 → 4.61 → 4.15) without changing the shape — confirming the binding wall is the **cap**,
> not the optimizer or schedule. The q/h loss gap is structural (normalized `val_h_1step ≈ 5.15`
> ≫ `val_q_1step ≈ 0.015`, `h_loss_weight` = 1.0): h is the carried, contraction-smoothed state
> while q is the forcing-pinned continuity readout. **Loss reweighting is a dead lever** (h
> already dominates the gradient; E17 σ_h test inert). The long curriculum buys *stability* not
> 1-step accuracy — a schedule-shortening probe is a compute question, not an h lever.

> **★ E17 (2026-10-28) — headwater attack: `mb_residual_bound = 1.0` wins; the K-floor fix is
> REFUTED** (12-cell single-seed box, `sava_small_v081_e17_headwater_attack`). A reduced
> Cartesian over `mb_K_min_dt ∈ {0.05,0.5,2.0}` × `mb_residual_bound ∈ {0.5,1.0}` ×
> `mb_sigma_h_floor ∈ {2.5,0.5}` on the adopted hybrid base (hps01 = exact E16 control).
> **Result decisively splits three ways:**
> - **K floor — REFUTED (sign was backwards).** Every `mb_K_min_dt ≥ 0.5` cell is catastrophic:
>   river_h NSE **−670 (K=0.5) / −13805 (K=2.0)**, pooled q KGE collapses **0.996 → 0.964 → 0.835**,
>   residual **fully pinned at the negative cap (frac 1.0)**, `volume_pbias` 337 → 548 → 2487 %,
>   `backbone_rho_max` 0.56 → 0.67. A larger K *lengthens* reservoir retention, so the backbone
>   over-stores **more**, not less — the opposite of the pre-registered expectation. The +26 m
>   backbone depth bias is intrinsic to the fast-relaxation small-K regime and must be absorbed by
>   the residual, never by loosening K. **Keep `mb_K_min_dt = 0.05`.**
> - **Residual bound — the WIN.** At K = 0.05, `mb_residual_bound 0.5 → 1.0` lifts river_h
>   spatial-median NSE **0.230 → 0.559** (2.4×, hps01 → hps07), relieves residual cap saturation
>   `frac_cap_neg` **0.374 → 0.256**, halves `volume_pbias` **337 → 204 %**, and q is unchanged /
>   slightly better (**pooled KGE 0.9971 — best in the series**). Stability holds: `backbone_rho_max`
>   0.56 < 1, `rollout_contraction` < 1, `fixed_val_rmse` finite. This is the structural
>   explanation of the q-good/h-bad split: the over-stored backbone needed more one-sided
>   (negative) residual headroom than the ±0.5 cap allowed.
> - **`mb_sigma_h_floor` — INERT.** 2.5 → 0.5 shifts river_h NSE by **< 0.015** at every K/bound
>   combination (hps01 0.230 vs hps04 0.244; hps07 0.559 vs hps10 0.557). Headwater
>   loss-observability is **not** the limiter. Keep the default 2.5.
>
> **Winner = hps07** (K_min 0.05, residual **1.0**, σ_h 2.5) — a single-knob change from the E16
> base. hps12 (K=2.0/bound 1.0/σ_h 0.5) died on a transient `CUDA error: invalid argument` in the
> already-refuted K=2.0 arm → no rerun warranted. The cap is still **~26 % saturated** at bound 1.0,
> so river_h skill is likely not yet maxed → 1-D `mb_residual_bound ∈ {1.0,1.5,2.0}` follow-up
> queued (`sava_small_v081_e19_residual_bound`). **New working base: `mb_residual_bound = 1.0`.**
> **Launch lesson reconfirmed:** manual `lr_start = 1.14e-4 --grad-clip 10` (hybrid no-knee).

> **★ E18 (2026-10-26) — the hybrid is STABLE at the full `sava_v081` domain** (single seed,
> `sava_v081_e18_fulldomain_hybrid`). The headline scientific result: on 8235 nodes /
> 585-hop diameter / Courant-p90 2226 — where the `theta_kinematic_wave` base provably
> diverges (epoch 2) — the hybrid completed all 250 epochs (16.9 h) and stayed contractive:
> `rollout_contraction` ρ̂ = **0.487 < 1**, `backbone_rho_max` **0.845 < 1** (vs 0.56 small
> Sava — higher Courant, still bounded), `fixed_val_rmse` **82 (finite**, theta = NaN),
> `peak_ratio_frac_gt2` **0.156** (theta 1.0), `volume_pbias` **3.8 %**, `mb_residual_rms`
> 0.072. **q is excellent basin-wide:** pooled KGE **0.923**, per-node q NSE median **0.966**
> (p10 0.689), qmin ≥ 0 everywhere. **`river_h` is scale-split:** positive at large outlets
> (+0.17…+0.25, std ratio ~0.7) but severely over-dispersed at the vast population of tiny
> flashy headwaters (ratio up to 17), dragging the spatial-median NSE to **−1.99** (p90 still
> **+0.57**). Same headwater weak spot as small Sava, amplified by node count — **confirms the
> `h/q` (short-`K`) mechanism** below and makes E17 the clear next move. **Runtime lesson:** the
> batch probe fit batch 32, so one full-domain seed is only ~17 h (not the 2–5 days estimated)
> → a multi-seed full-domain run is now affordable.

> **★ E16 (2026-10-26) — multi-seed confirmation: the hybrid is ROBUST** (5 seeds,
> `sava_small_v081_e16_hybrid_confirm`). Reruns the adopted `muskingum_continuity` base on
> small Sava with 5 seeds and plain zscore (Feature 2 dropped as inert). The E15 result holds
> tightly and is not a seed fluke: river_h spatial-median NSE **+0.23** band, pooled q KGE
> ~0.996, ρ̂ ≈ 0.39, `backbone_rho_max` 0.559, `frac_gt2` 0, qmin ≥ 0. The headwater
> over-dispersion persists exactly as in E15. **Autotune lesson confirmed:** the hybrid's
> contracting backbone means the LR range test has **no divergence knee**, so the auto-picker
> collapses to the LR floor — supply `lr_start` manually (≈ 1.14e-4 small Sava, ≈ 1e-4 full
> domain) with `grad_clip = 10`. Both confirm the hybrid as the working base.

> **★ E15 (2026-10-25) — the `muskingum_continuity` B/C-hybrid RESOLVES `river_h`.** A clean
> 2 (mb_formulation) × 3 (inflow normalization) × 2-seed A/B on the E13b base. **Feature 1
> (formulation) is a decisive win:** the hybrid (carried storage `h` + contracting reservoir
> backbone + out-of-loop exact continuity `q` readout + bounded learned residual) gives the
> first positive `river_h` NSE in the series (spatial-median **+0.22** vs theta ≈ −112) with
> correct dynamic range (per-gauge std ratio 1.2–1.5 vs theta 4–5, cross-checked on the
> free-rollout timeseries — real tracking, not collapse), best-ever **pooled q KGE 0.9963**
> (q now the continuity readout, physically ≥0), **finite** `fixed_val_rmse` 0.44 (theta =
> NaN), `peak_ratio_frac_gt2 → 0` (over-shoot gone), `volume_pbias` 16 % (vs 255–400 %),
> `mb_residual_rms` 0.017 (vs 1.1–1.26), and `rollout_contraction` ρ̂ = 0.33 < 1 (backbone ρ
> median 0.048 / max 0.56). Near-deterministic across seeds (~1e-4). **Feature 2
> (nonlinear inflow normalization) is INERT** — zscore/log1p/asinh indistinguishable within
> each arm (closed lever). **One weak spot:** smallest-catchment headwater `node48` h still
> over-disperses (hNSE −69, ratio 8.85) but 9× better than theta's 77× explosion. **Metric
> caveat:** the hybrid's higher `final_val_loss` (7.86 vs 0.13) is NOT a regression — it
> carries `h`, so the normalized composite loss is in different units/channel; judge on the
> deployed free-rollout skill above. **Adopted as the new working base** (see PROPOSED).

> **Caveat (R5b, 2026-10):** all experiments below predate two fixes: (1) the mass-balance layer
> used the lateral inflow without the upstream-area factor (now default; `mb_inwater_unscale = false`
> reproduces these runs), and (2) the layer diagnostics were evaluated at the predicted instead of
> the previous state. Treat the `h_raw` / floor-fraction / net-flux / volume-budget numbers
> below as not comparable with new runs. See `docs/TODO.md` R5b.

> **⚠ Cross-cutting finding from E1 + E2 + E3 + E4 (read before any
> peak-accuracy run).** No configuration tested so far produces a *faithful*
> stable 30-step free rollout. The rollout **attractor** depends on the LR, and
> the **loss function (MSE vs Huber) is not the lever**:
> - **E1/E2 (MSE, lr ≈ 1.3e-4):** rollout **over-predicts and diverges to +Inf**
>   from every anchor, regardless of start-flow percentile (E1) and `grad_clip`
>   (E2).
> - **E4 (Huber δ0.5 λ2, lr = 1.3e-4):** stiff fixed-horizon anchors **diverge
>   upward like E1/E2 MSE** (`frac_gt2 = 1.0` from **epoch 2**, peak_ratio ~1e13),
>   **but the benign daterange is far worse than MSE** — outlet 286× (35,012 vs
>   122) vs MSE's 1.9×. So holding LR fixed, MSE→Huber keeps the stiff-anchor
>   failure but **additionally destabilises the benign rollout** (δ-tail effect).
> - **E3 (Huber δ0.5, autotuned lr = 0.012, ~90×):** rollout **under-predicts and
>   collapses to ~0** (even negative flows) — "bounded" anchors, but degenerate.
>
> **Disentangling conclusion (E4).** E3's collapse-to-zero was **LR-driven** (the
> ~90× jump), **not Huber-driven**: at the stable LR, Huber's *stiff fixed-horizon
> anchors* diverge upward like MSE. **But the loss is not irrelevant** — on the
> benign daterange trajectory, Huber (δ0.5) is ~150× worse than MSE at the same LR
> (outlet 286× vs 1.9×), most likely from Huber's **δ linear tail** under-
> penalising large errors (NOT the peak-weight λ, which is per-node-relative and
> nearly dormant).
>
> **δ-sweep conclusion (E5) — loss-retuning workstream CLOSED.** Sweeping the
> Huber knee `δ ∈ {0.25…5}` confirms **both** halves: the benign-path
> over-prediction shrinks **monotonically** as δ→5 and asymptotes to MSE (δ-tail
> mechanism real), **but** the rollout instability is untouched — all 32
> fixed-horizon anchors diverge at every δ, and the amplification is **δ-invariant**
> (`amp ≈ 11.2–12.0`, `mb_gain = 21.9` in all cells, = E1). The loss moves *where*
> the benign trajectory sits, not *whether* the rollout is stable. **The loss knob
> is exhausted; use MSE and attack the rollout operator directly.** So: **LR sets
> the attractor (+∞ ↔ 0); loss shapes the benign-path magnitude only; prefer
> MSE.** Neither loss yields a faithful rollout. **Always cross-check a "bounded"
> fixed-horizon RMSE against the daterange pred-vs-true magnitude and pooled
> PBIAS/peak_ratio** — both a collapse-to-zero and an explosive over-prediction
> can look "finished" (and divergent magnitudes are chaotic: E4 & E5 same config
> gave outlet 286× vs 23,557× — trust trends, not single ratios). The rollout-path
> discrepancy is *resolved* (2026-09-07, not a code bug): the fixed-horizon metric
> is faithful; it's the model that's unstable. The standing priority is a
> **training-time error-correction mechanism** (rollout-gradient mode —
> detached/pushforward, **E6**; **noise injection**; longer curriculum) — **NOT**
> `mb_theta < 1` (already swept: θ=1 is the most stable, lower θ diverges) and
> **not** loss retuning (exhausted by E5).
>
> **E6 — the mechanism IS attackable (the positive result).** The rollout-gradient
> mode is the first lever to move the learnable q→h amplification: `pushforward`
> lowers `amp` 11.03→**6.37** (invariant to loss/δ/θ before this), is the **only**
> mode with a **finite** fixed-horizon RMSE (61,092 vs full_bptt 9.4e18), and wins
> every benign-rollout metric (pooled KGE 0.876, per-node NSE p10 0.85) at 2.4×
> lower cost. Confirms the instability is **autoregressive exposure bias**, fixable
> in *what state the model trains on*, not the objective. Caveats: it only **damps**
> (frac_gt2 still 1.0), and it **regresses the 1-step fit + `river_h`** (endpoint-
> only supervision). `detached` is a net negative; drop it. Next: fix the
> pushforward h/1-step regression (hybrid loss) and stack **pushforward × noise ×
> q≥0 floor**.
>
> **E7 — the q≥0 floor is the real boundedness win; noise is a weak, chaotic
> lever (partial negative).** Two surprises from the noise sweep on the
> pushforward base. **(1) The floor, not noise, did the heavy lifting.** `hps1`
> (noise=0) is the E6-pushforward config unchanged *except* for the now-always-on
> `_floor_q_norm_nonnegative` (src/gnn.jl); it moved `best_val_rmse` **1196 → 5.60**
> and final fixed RMSE **61,092 → 95** (finite) — ~200–600×, well beyond E5's ~80×
> chaotic band, so the floor is the driver (seed-confounded but too large for seed
> alone). **(2) The hypothesised mechanism — noise lowers `amp` — is REJECTED:**
> `amp` is flat at 6.8–7.5 across all five cells, uncorrelated with noise. Noise
> *did* pull `frac_gt2` off 1.0, but only at 0.01 (0.844) and 0.1 (0.875), while
> 0.03 **diverged** (final RMSE 1e13) and 0.3 stayed at 1.0 — a non-monotone
> zig-zag = weak signal under seed chaos, not a dose-response. Noise mildly helps
> benign skill (KGE 0.782→0.908, pbias 11.7→4.7 with dose) and the 1-step/h fit is
> best at 0.1 (`val_q_1step` 0.109, `val_h_1step` 6.24), but `river_h` NSE stays
> ~−93 — **noise does NOT fix the pushforward h/1-step regression** (that is E9's
> job, as predicted). Standing read: adopt a **mild** noise (~0.05–0.1) as a cheap
> regulariser, credit the **q≥0 floor** as the boundedness win to carry forward,
> and treat `frac_gt2` gains as fragile until confirmed across seeds. Priority
> stays **E9 (hybrid loss)** for the unresolved h/1-step regression.
>
> **E8 — deepening the curriculum on *pure* pushforward is a NET NEGATIVE.**
> Pushing the deepest curriculum phase from horizon 10 → 20 → 30 (to close the
> train/eval-horizon gap) **backfired**: `frac_gt2` got *worse* with depth
> (0.75 → 0.875 → 1.0), final fixed RMSE degraded (9.3 → 15.7 → **3.6e6**), and the
> cell trained *all the way to* horizon 30 still diverges at 30 — so the
> hypothesis (train to eval horizon ⇒ close the gap) is **refuted**. Worse, depth
> **destabilises pushforward training**: the horizon-30 cell logged **137
> non-finite skips / 66 back-offs / max grad 1.2e16**, and the final models diverge
> (val_rollout 416 @20, **3.9e13** @30). And it **starves the 1-step/`river_h`
> map** even harder (val_h_1step 8.6 → 122 → 161). **⚠ CONFOUND — this sweep does
> NOT cleanly isolate depth.** With a fixed 250-epoch budget, deeper = more phases
> = fewer epochs each; the `steps=1` teacher-forced budget was **halved** (50 → 25)
> to make room, and **all three best checkpoints land in the `steps=1` phase**
> (epochs 18/10/22 — before any deep rollout training). So (a) the 1-step/`river_h`
> starvation is at least as much a **shallow-budget** effect as a depth effect, and
> (b) the apparent "skill improves with depth" is **misattributed** — those
> checkpoints never saw deep training, so it is shallow-phase/seed variance, not a
> depth benefit. What IS cleanly depth-driven: the horizon-30 **gradient
> explosions** (137 skips / 66 back-offs / max grad 1.2e16) and diverging final
> models. **Conclusion: on pure pushforward, deepening as-designed is a net
> negative — but a clean depth test (holding the shallow budget fixed) is still
> owed; run E9 first, then a proper schedule study.** (Seed note: this control got
> `frac_gt2 = 0.75` vs E7's identical-config 1.0 — reconfirms `frac_gt2` is
> seed-chaotic.) Priority stays **E9**.
>
> **E9 — the hybrid loss fixes the *teacher-forced* 1-step metric, but that does
> NOT carry to the free rollout (the deflating keystone result).** Sweeping
> `pushforward_tf_weight = (1−α) ∈ {0,.25,.5,.75}` (adds a teacher-forced 1-step
> term to the endpoint-only pushforward loss) recovers the **teacher-forced**
> `val_q_1step` (0.152→0.017 at tf=0.25, ≈ full_bptt) and `val_h_1step` (9.34→1.55)
> monotonically and strongly. **But those are one-step, ground-truth-fed errors —
> not deployed skill.** In the actual free-rollout validation timeseries (the thing
> that gets plotted) the tf=0.25 gain nearly evaporates: outlet `river_q` RMSE
> 13.30→12.27 (−8%, plausibly within the seed band), MAE −27% and peak ratio
> 0.71→0.86 are the only clear wins and they are **outlet-only**; upstream gauges
> are a wash or slightly worse (node152 +39%), and rollout `river_h` is **mixed to
> worse** (outlet RMSE 3.91→6.40, +64%). So the E6 1-step/`river_h` regression is
> **not** meaningfully fixed where it matters, and the 3.3× wall-clock cost buys
> little. The genuine, seed-robust findings survive: (1) the low-amp pushforward
> solution is **lost the instant any tf is added** — `amp` jumps 7.7→**13.5**;
> (2) `tf ≥ 0.5` is **catastrophic** — over-prediction (outlet 0.71→1.26, pbias
> 6.8→20.4) → fixed-horizon RMSE **1e6→1e31**; (3) `amp` **decouples from rollout
> stability** under hybrid training, undercutting E6's "amp is the mechanism" story.
> **Revised verdict: tf=0.25 is NOT worth adopting on this single-seed evidence** —
> the improvement is a teacher-forced-metric artifact plus a modest outlet-only q
> gain at 3.3× cost and worse outlet h. **Pure pushforward stays the base.** If
> pursued, tf=0.25 needs a multi-seed run proving the outlet peak/MAE gain is real
> and not seed noise. Lesson: judge this loss on **free-rollout** timeseries, never
> on `val_*_1step`.
>
> **E10 — peak-weighting is a CLOSED lever (the series-ending null).** Sweeping the
> per-node `peak_lambda ∈ {0,1,2,4}` on the pushforward base finally made the weight
> **bite** (λ=2: `w_mean` 1.37, `c_peak` 0.996 — vs E5's inert 1.0005), so this is a
> real "weighting does not help" result, not a dormant-lever artifact. `amp` is dead
> flat (7.0–7.3, rollout-neutral) and pooled KGE flat (0.82–0.85), but on the
> **deployed free-rollout** timeseries every weighted cell is *worse* at the two
> largest nodes (outlet q RMSE +24–37%, node74 +60–80%) because the weight drives
> **over-shoot** (node74 peak ratio 0.87→1.4). The pooled `peak_ratio` drifting to
> 1.0 is over-shoot cancelling under-shoot, not skill; the only clean positive (mild
> FHV) is offset by the RMSE cost. `river_h` and 1-step are untouched. **Verdict:
> stop tuning the loss (E4→E10 all confirm loss shape is orthogonal to the rollout
> operator); the binding failures — `river_h` (NSE ~−120 everywhere) and outlet-
> dominated rollout error — need the distribution/scaling work (TODO §1), which is
> now the priority.** (Process note: hps1 λ=0 is a 4th pure-pf replicate; fixed-
> horizon final RMSE now spans {9.3, 30.7, 95, 1559} — hopelessly seed-dominated.)
>
> **E11 — the new feature scaling is a real `river_q`/KGE win but does NOT fix
> `river_h` (corrected after reading the timeseries — the aggregate metric lied).**
> The distribution/physics-aware normalization (log1p skewed statics + area-normalised
> `river_inwater` + `log1p(upstream_area)` context feature) on the pure-pushforward
> base, 5 seeds, delivers a genuine `river_q` improvement — **pooled KGE best-in-series
> (0.919 ± 0.033)**, chronic over-prediction gone (pbias ≈ 0), q tracks peaks well at
> every gauge (std(pred_q)/std(truth_q) ≈ 0.8–1.1), `amp` unchanged (6.65 ± 0.78, as
> designed). **But the headline "river_h fixed" from the aggregate NSE is an
> ARTIFACT.** The `river_h` spatial NSE −118 → −4.64 is a *failure-mode change, not
> skill*: on the deployed free-rollout timeseries the model predicts a **near-constant
> `river_h` at upstream nodes** (std(pred_h) = **0.000** at headwater `node48` across
> all 5 seeds — a dead flat line; `node183` mean 0.04 vs truth 0.23) and **over-shoots /
> oscillates downstream** (std ratio 3–8 at the outlet, spiking to 10+ vs truth ~1–2).
> The old base's `node48` h RMSE 17.08 was an *exploding* seed, so the "87×" claim just
> compared a flatline to an explosion — both worthless. `river_h` remains an **open
> binding failure**; the normalization changed how it fails (upstream collapse instead
> of explosion), it did not give it skill. The stiff fixed-horizon 30-step rollout also
> still diverges for all seeds (`frac_gt2 = 1.0`). **Adopt the new scaling for the q/KGE
> gain, but `river_h` is NOT resolved — it (upstream collapse + downstream over-shoot)
> plus the outlet flux-accumulation amp are now the top open problems, likely needing an
> MB-invasive fix to the analytic h(q) derivation, not another feature.** (Lesson: a
> falling RMSE/NSE at small-truth nodes can be a degenerate constant — always check
> std(pred)/std(truth) per node and look at the plots.)
>
> **E13b — σ-hardened DEPTH ladder (the clean re-run of E13): the decontaminated depth
> answer is "deepening does NOT help the deployed rollout or `river_h`; it only tautologically
> tames the FIXED-horizon-30 over-shoot by training on it" — and it PARTIALLY CORRECTS E13's
> "deeper is worse for stability" claim.** Same design as E13 (6×50 = 300 per cell, only the
> deepest horizon varies 10/20/30), 2 seeds, but on the σ-hardened base (σ floors 2.5/0.002,
> LR 2.58e-4 / `grad_clip` 10 reused from E12b — E13b's own autotune failed). **(1) deployed
> free-rollout q is good and roughly depth-INVARIANT** (pooled KGE 0.90 / 0.95 / 0.93; outlet
> q RMSE 7–14, peak ratio 0.74–0.94) — schedule stays orthogonal to the q operator, RE-CONFIRMS
> E8/E10/E13. **(2) NEW, and a partial correction to E13:** the deepest cell (max30, trained
> AT the eval horizon) is the ONLY one that bounds the FIXED-horizon 30-step over-shoot —
> `frac_gt2` 1.0 / 1.0 / **0.70** (tight, both seeds), `fixed_val_rmse` 1.6e5 / 5.7e12 / **7.4**.
> E13 called deep cells "worse / NaN"; that was largely the σ-contamination — on the hardened
> base the deep cell is bounded. BUT this is tautological (training on 30-step optimises the
> 30-step endpoint), it does NOT transfer to the deployed free rollout, and it costs the 1-step
> loss (train_loss 0.03 → 0.5–1.4) and `river_h` (NSE −5.28 → −6.70). **(3) `river_h` is STILL
> broken at every depth** — headwater `node48` exact dead-flat 0.0 (all cells), outlet h explodes
> 15–72 m (truth 2.84) at every depth. Deepening is NOT the `river_h` lever. **(4) ⚠ σ-floor 2.5
> is INCOMPLETE for the deepest window:** it decontaminated the training `grad_norm` for nhz ≤ 21
> (phase-1 grad 1.6–2.2, vs E13's 143000) but the deepest window (nhz 31) STILL blows up in
> phase-1 (grad 582–756), and the validation h-channel metric `val_h_1step` still scales with
> the window (2.7 → 6800 → 8000 for nhz 11/21/31) at every depth — so the deep-cell numbers carry
> a residual-contamination asterisk, and a higher σ_h floor (or an h-loss renormalisation that is
> window-invariant) is still owed. **Net: the schedule is not a lever for the binding failures
> (`river_h`, deployed-rollout q); train-to-eval-horizon only buys a bounded fixed-horizon-30 q
> at the cost of 1-step/h; the σ base needs a bit more hardening for the deepest window.**
>
> **E12b — the σ-HARDENING (TODO §1b) is VALIDATED: it kills the gradient landmine and
> preserves `river_q`, the clamp-fix is confirmed, but `river_h` is STILL broken (as
> predicted — σ-floor is necessary-not-sufficient).** Re-run of E12 on the σ-hardened base
> (per-node σ + `mb_sigma_h_floor = 2.5`, `mb_sigma_q_floor = 0.002` ≈ each channel's p5,
> smooth floor ON with the FIXED softplus, LR re-autotuned → `lr_start = 2.58e-4` (~2×),
> `grad_clip = 10`), 5 seeds. **(1) The σ-floor fixed the gradient inflation** — phase-1
> (horizon-1) `grad_norm` median is now **1.6–2.2** across all seeds (E13's contaminated
> deep cell was 143000) and the overall median grad is **~22–23**, back in the E11 healthy
> band (was E12 85–240). §1b's stated goal is met. **(2) The 2.0 m clamp fix is confirmed**
> — the outlet `river_h` is **0/222 pinned at 2.0** in every seed (E12 had 105/222 at
> exactly 2.0); h is now free and promptly explodes to **12–25 m** (truth 2.84), which
> *retroactively proves* E12's "boundedness" was purely the cap. **(3) `river_q` survives
> the un-clamping** — 4/5 seeds pooled KGE **0.83–0.89** (s01 is the seed-chaos outlier at
> 0.27, dragging the mean to 0.745 ± 0.268), per-gauge q NSE 0.65–0.97, q std ratios ≈1.0,
> outlet q peak 100 vs truth 122. **(4) `river_h` is STILL degenerate at both ends** —
> headwater `node48` is an **exact dead-flat 0.0** (std=0, all seeds) EVEN WITH the fixed
> smooth floor, and downstream over-disperses/explodes (outlet std ratio 3.8–5.2, h_max
> 12–25 m; `frac_gt2 = 1.0`; `river_h_nse` −5.27 ± 0.14; `fixed_val_rmse` now huge/NaN
> since nothing caps h). **Net: §1b is COMPLETE and UNBLOCKS the queue — the σ base is now
> stable and the clamp confound is gone — but `river_h` needs the MB REFORMULATION (h not
> slaved-then-floored from q; B/C-hybrid), exactly as the E12/E13 conclusion stated. Adopt
> the σ floors as the new base; do NOT expect any h skill until the reformulation.**
>
> **E13 — budget-controlled schedule-DEPTH study: deepening does NOT help (the q side
> is flat, the h side gets WORSE), but the deep cells are CONTAMINATED by a per-node-σ_h
> h-channel explosion, so the clean depth answer needs a hardened base.** Fixing E8's
> confound (6 phases × 50 epochs = 300 total for every cell; only the deepest horizon
> varies 10/20/30), 2 seeds each, on the E11-adopted base (per-node σ, smooth floor OFF):
> **(1) the deployed q rollout is depth-INVARIANT and good** — outlet q RMSE 8.5–10.3,
> peak ratio 0.80–0.84 at every depth (schedule stays orthogonal to the q operator, as
> E8/E10 found); the one catastrophic pooled KGE (hps1_s02 −38) is an *upstream-node*
> divergence (its outlet q is fine), i.e. seed chaos, not depth. **(2) Deepening makes
> `river_h`/stability WORSE, not better** — outlet h over-shoot grows monotonically with
> depth (std ratio 4.4 → 9–10.6, h_max 22 → 35 m vs truth 2.8), `amp` explodes 12 → ~90 →
> ~200, curriculum val_rollout diverges harder (hps1 <0.1 → hps2 1e5–1e7 → hps3 NaN), and
> the 30-step `frac_gt2`/`fixed_val_rmse` are seed-chaotic with the deepest cell NaN. So
> the "train deeper to close the eval-horizon gap / contract amp" hypothesis is **REFUTED**
> — deeper is neutral-to-negative, now WITHOUT E8's dilution confound. **(3) BUT E13 is
> contaminated:** the h-channel loss explodes with the dataset window length (val_h_1step
> 2.9 → 7.8e6 → 1.5e7 as nhorizon 11→21→31) **from phase 1** (horizon-1!), and the deepest
> cell's training grad_norm blows up from epoch 1 (4.5 → 143000). This is the per-node-σ_h
> instability (σ_h down to 0.031 → 1/σ_h² gradient weight), the SAME base issue flagged
> after E12 — not a genuine rollout-depth effect, but mechanically entangled with depth
> because deeper ⇒ longer window. **Net: deepening the curriculum is not the `river_h` lever
> (it makes h worse and is orthogonal to q); the clean depth question can only be answered
> after the base is hardened (σ_h floor + LR retune). river_h (floor OFF) is back to the raw
> E11 failure — downstream explodes, headwater flat — reconfirming it needs the MB
> reformulation, not scheduling.** (Lesson: when a knob (depth) co-varies with a hidden
> quantity (dataset window length), a monotone trend can be the hidden quantity's artifact —
> check whether the effect appears in phase 1 where the nominal knob is inactive.)
>
> **E12 — per-node σ + smooth h-floor is a real STABILITY + `river_q` win but does NOT
> fix `river_h` (necessary-but-not-sufficient, exactly as TODO §1a predicted).**
>
> **⚠ CORRECTION (2026-09-19) — the smooth-floor arm was BUGGY; E12's "stability /
> boundedness" wins are largely an ARTIFACT and E12 must be re-run.** `mb_smooth_h_floor`
> imposed a hard ceiling `h ≤ h_floor_softness·40 = 0.05·40 = 2.0 m` on EVERY node: the
> softplus overflow guard `clamp(x/β, −40, 40)` also clamped the *positive* side, so any
> depth above 2.0 m saturated at exactly 2.0. This is the source of the outlet `river_h`
> 0↔2 rail (node1 had 105/222 samples pinned at exactly 2.0; nodes 74/152/183 also cap at
> 2.0 despite different σ/μ/postscale — the tell of a physical-space clamp). Consequences:
> (a) the "downstream over-shoot bounded" (outlet std ratio 5.92→1.37, no explosion) is
> the 2.0 CAP, not learned skill; (b) the "finite `fixed_val_rmse` 1e9→24.6" is largely
> the cap too — capping h at 2.0 breaks the h→state→q feedback that let E11 explode, so
> the boundedness "win" is confounded by the bug; (c) the KGE 0.940 is confounded (per-node
> σ + cap bundled). Bug fixed in `_nonnegative_floor` (numerically-stable softplus, no
> positive cap; [src/gnn.jl](../src/gnn.jl)). **E12's per-node-σ arm can only be read
> cleanly with the smooth floor OFF; re-run before crediting any stability gain.** (Net
> lesson: a *strict* rail like 0↔2 is almost always a code clamp — check the raw values for
> an exact bound before theorising.) The pre-correction verdict below is retained for the
> record but its stability/boundedness claims are SUSPECT.
>
> The first MB-invasive test (per-node (μ_i,σ_i) for q/h/inwater as the new default, +
> `mb_smooth_h_floor`) on the E11 base, 5 seeds, delivers genuine gains: **pooled KGE
> 0.919 → 0.940 ± 0.029** (best-in-series, pbias centered), outlet q RMSE ~12.1→~10.7,
> and — the headline stability result — the free rollout **no longer explodes**:
> `fixed_val_rmse` went from ~1e9 (E11 diverged, NaN/1e9) to **24.6 [11.8, 38.3], finite
> for all 5 seeds**, and the downstream `river_h` over-shoot is bounded (outlet
> std(pred_h)/std(truth_h) 5.92→1.37, h RMSE 3.10→1.02). **BUT `river_h` still has NO
> skill anywhere.** (1) The headwater `node48` `river_h` is STILL an **exact dead-flat
> line at 0.0** (std(pred_h)=0.000 all seeds; its q is excellent, RMSE 0.088) — per-node
> σ did not reach it, the primary success criterion **FAILED**. (2) The "improved" outlet
> std ratio 1.37 is a **rail-to-rail 0↔2 bimodal square wave** (pred-vs-truth railed at 0
> and 2, no correlation) — the ratio only fell because the oscillation is now bounded,
> not because it tracks. **⚠ The E11 lesson RECURS in a new disguise: the std ratio
> misled just like the NSE did — a bounded garbage oscillation can have std ≈ truth's.
> ALWAYS look at the pred-vs-truth scatter/plot, never one summary stat.** Mechanistically
> (as §1a's honesty note predicted): the smooth floor gave gradient but did NOT reduce
> firing (`frac_h_raw_neg` network 0.62→0.69, p90≈1.0), and `amp`/`mb_gain` did NOT drop
> (6.65→9.38, 22.9→46.25 — the mb_gain rise is a per-node-stiffness *diagnostic-definition*
> change inflated by the stiffest node, not real destabilization, since the actual fixed
> RMSE fell). The stiff fixed-horizon still mostly diverges (`frac_gt2` 1.0→0.925). **Adopt
> per-node σ for the q + boundedness win; leave the smooth floor OFF until an A/B credits
> it; `river_h` is unresolved and now needs the MB REFORMULATION (h not slaved to q; B/C-
> hybrid, notes/mass_balance_formulations.md), not more scaling/floor knobs.**

## E18 — full-domain hybrid deployment (stability at scale), single seed — `sava_v081_e18_fulldomain_hybrid`

**NAME:** the adopted `muskingum_continuity` hybrid base deployed on the **full `sava_v081`
basin** (8235 nodes, 585-hop diameter, Courant median/p90/max 152/2226/111727, ~14k unsteady
cells) — the scale where the `theta_kinematic_wave` base provably diverges (epoch 2).
5-phase `[1,2,5,8,10] × 50 = 250` epochs, `repetitions = 1` (robustness deliberately
sacrificed for runtime). Autotuned config: `batch_size = 32` (memory probe), `lr_start = 1e-4`
(**manual** — the range test failed, see below), `lr_peak_decay = 0.661` (probe), `grad_clip
= 10`. Preceded by a self-terminating `config_stabilitycheck.toml` (10 ep, compressed
curriculum, batch 2) which passed. Run `sava_v081_e18_fulldomain_hybrid_hps01_s01`.

**HEADLINE METRICS (free-rollout deployed daterange + per-epoch stability):**

| metric | E18 (full `sava_v081`) | E16/E15 (small Sava) | theta at full scale |
|---|---|---|---|
| `rollout_contraction` ρ̂ | **0.487** | 0.33–0.39 | diverged |
| `backbone_rho_max` | **0.845** (< 1) | 0.559 | n/a |
| `fixed_val_rmse` | **82 (finite)** | 0.44 | NaN |
| `peak_ratio_frac_gt2` | **0.156** | 0.0 | 1.0 |
| `volume_pbias` | **3.8 %** | 16 % | 255–400 % |
| `mb_residual_rms` | 0.072 | 0.017 | 1.1–1.26 |
| pooled q KGE | **0.923** | 0.996 | 0.72–0.77 |
| `river_h_nse` (spatial-median) | **−1.99** | +0.22 | ≈ −112 |
| train duration | **16.9 h** (batch 32, 250 ep) | — | — |

**Per-node distributions (8235 nodes):** q NSE mean 0.895 / median **0.966** / p10 0.689 /
p90 0.999 (q excellent everywhere, qmin ≥ 0); river_h NSE mean −65 / median −1.99 / p10 −77 /
p90 **+0.57** (a meaningful minority positive — the larger catchments).

**Per-gauge (free rollout):** large outlets (node3898_r5, node3966_r4, node4923_r2) river_h
NSE **+0.17…+0.25**, std ratio ~0.65–0.79, q NSE 0.70–0.78, peak 0.81–0.84 — well-behaved.
Tiny headwaters over-dispersed: node5879_r5 hNSE −414 / ratio **17.0** (truth σ 0.071),
node764_r4 −2.84 / 2.79, node2408_r2 −0.21 / 2.0 — yet q excellent at all (qNSE 0.96–0.999).

**FINDINGS:**
1. **✔✔ the structural-stability claim SCALES.** The hybrid is the first formulation to train
   stably on the full Sava: ρ̂ = 0.49 < 1, `backbone_rho_max` 0.845 < 1 (rose from 0.56 with
   the stiffer Courant regime but stayed bounded), finite past-horizon rollout, `frac_gt2`
   0.16, `volume_pbias` 3.8 % — where theta diverges at epoch 2. The core design guarantee
   (unconditional reservoir-backbone contraction) holds at 8235 nodes.
2. **✔ q is excellent basin-wide** — pooled KGE 0.923, per-node NSE median 0.966, qmin ≥ 0.
3. **✖ `river_h` is scale-split** — positive at large outlets (+0.17…+0.25) but severely
   over-dispersed at the vast population of tiny flashy headwaters, so the spatial-median
   (−1.99) is dragged negative by node count (p90 still +0.57). SAME weak spot as E15/E16,
   amplified. See the `h/q` mechanism in the E16 entry below — it is identical here.
4. **Runtime:** batch 32 fit well → 16.9 h for one full-domain seed (far under the 2–5 day
   estimate), so a multi-seed full-domain confirmation is now affordable.
5. **Autotune:** the full-domain LR range test failed for the same no-divergence-knee reason
   as E16 (all inits near-floor, "no robust finite recommendation"); `lr_start = 1e-4` /
   `grad_clip = 10` supplied manually trained cleanly.

---

## E16 — multi-seed hybrid confirmation (robustness), 1 cell × 5 seeds — `sava_small_v081_e16_hybrid_confirm`

**NAME:** a full-length multi-seed rerun of the adopted `muskingum_continuity` base on small
Sava to confirm the E15 single-cell result is robust (not a seed fluke) with a re-autotuned
LR. Config = E15 hybrid winner (8×64/mlp2, increment, pushforward, `[1,2,4,6,8,10]×50`, σ
floors 2.5/0.002, log-area, `mb_residual_bound = 0.5`), **plain `zscore`** (Feature 2 dropped
as inert per E15), `repetitions = 5`. Re-autotuned: `lr_start = 1.14e-4` (manual — range test
has no knee), `grad_clip = 10`, `lr_peak_decay = 0.9`, batch 8. Runs
`sava_small_v081_e16_hybrid_confirm_hps01_s01..s05`.

**SUMMARY (5-seed):** river_h spatial-median NSE **+0.23** (tight band), pooled q KGE ~0.996,
ρ̂ ≈ 0.39, `backbone_rho_median` 0.048 / `backbone_rho_max` 0.559, `frac_gt2` 0, qmin ≥ 0 —
all reproduce E15 within seed noise.

**FINDINGS:**
1. **✔ the hybrid is ROBUST** — 5 seeds reproduce the E15 river_h/q/stability profile tightly;
   the result is not a single-seed artifact. Adopted base confirmed.
2. **✔ LR-robust** — trained cleanly across seeds with manually-supplied `lr_start = 1.14e-4`.
3. **⚠ autotune no-knee gotcha** — the contracting backbone means the LR range-test loss never
   diverges (dips to a shallow min then wanders flat to lr=1.0 with bounded grad-norm), so the
   Leslie-Smith auto-picker collapses to the LR floor and `aggregate_lr_recommendations` errors
   "no robust finite recommendation". **For the hybrid, always supply `lr_start` manually.**
4. **⚠ the headwater over-dispersion persists** — exactly as E15.

**The `(q,h)→error` relationship (E16 + E18, per-cell diagnosis).** Investigated which cells
the poor `river_h` lives in. The controlling variable is the **`h/q` ratio** (mean depth ÷
mean discharge = the backbone linear-reservoir storage timescale `K = μ_h/μ_q`), **not q or h
alone:**
- Spearman ρ of per-cell h-NSE vs predictors: **q magnitude −0.12 (E16) / −0.02 (E18)**
  (uncorrelated), h magnitude +0.05 / +0.38, **`h/q` ratio +0.25 / +0.30**.
- The q×h quartile grid of median h-NSE is blue (good) on the diagonal and upper-right
  (`h ≥ q`) and dark-red (catastrophic) in the lower-left triangle (`q ≫ h`): E18 q3×h1 = −62,
  q4×h2 = −85; E16 q4×h3 = −4.3. Neither a fixed-q row nor a fixed-h column is uniformly bad.
- Splitting by `h/q` tercile is monotonic in BOTH experiments: low `h/q` (q≫h, flashy/steep)
  → worst h-NSE AND highest h std ratio (over-dispersion: E16 2.08, E18 3.49); high `h/q`
  (h≫q, deep/slow) → best h-NSE, std ratio → ~1.5–1.9. q NSE stays 0.8–1.0 across all terciles.
- **Interpretation:** the reservoir backbone over-disperses the sharp, shallow depth signal of
  short-`K` (flashy headwater) cells; deep high-`h/q` channels are accurate. E18 is the same
  structure as E16, shifted two decades lower in `h/q` and far more populated in the failing
  corner — "same mechanism, amplified." → E17 should target low-`h/q`/short-`K` cells (raise
  the `K`-clamp floor, more `mb_residual_bound` headroom there). Plots:
  `e16_hq_ratio_diagnosis.png`, `e18_hq_ratio_diagnosis.png` (in each run's output dir): Panel
  A = h-NSE vs `h/q` colored by std ratio; Panel B = q×h quartile heatmap of median h-NSE.

---

## E15 — MB-formulation × inflow-normalization A/B (the `river_h` fix), 6 cells × 2 seeds — `sava_small_v081_e15_newfeatures_ab`

**NAME:** two orthogonal new features crossed in one box search on the E13b known-best base
(8×64 processor, mlp2, increment h-loss, pushforward, 6-phase `[1,2,4,6,8,10]×50 = 300`,
per-node σ floors 2.5/0.002, `log_upstream_area`, `lr_start = 2.58e-4`, `grad_clip = 10`).
**Feature 1** = `model.mb_formulation` ∈ {`theta_kinematic_wave` (legacy q-state kinematic
wave, the amp≈12 baseline; `mb_theta = 1` applies), `muskingum_continuity` (B/C hybrid:
carried storage `h`/`S` advanced by a contracting implicit-Euler reservoir backbone
`P = (I+dt·D−dt·A·D)⁻¹`, spectrum `1/(1+dt/K) < 1`; `q` diagnosed out-of-loop by the exact
continuity readout `(I−A)⁻¹(I_lat − dS/dt)`, never fed back; decoder freedom = bounded
source residual `h = h_bb + ρ_max·tanh(Δ)`, `ρ_max = mb_residual_bound = 0.5`)}.
**Feature 2** = `model.normalization.river_inwater` ∈ {`zscore` (control), `log1p_zscore`,
`asinh_zscore`} — an ENCODER-INPUT-ONLY nonlinear pre-standardisation (MB/loss/rollout keep
the affine z-score state, so it is orthogonal to feature 1). GRID: 2×3 = 6 cells × 2 seeds =
12 runs. Cells: hps01–03 = theta × {zscore, log1p, asinh}; hps04–06 = hybrid × {same}.

**SUMMARY (per cell, 2-seed mean; free-rollout deployed daterange + per-epoch stability):**

| cell | formulation | inflow norm | pooled q KGE | `river_h_nse` (spatial-median) | ρ̂ (`rollout_contraction`) | `fixed_val_rmse` | `frac_gt2` | `volume_pbias` | `mb_residual_rms` |
|---|---|---|---|---|---|---|---|---|---|
| hps01 | theta | zscore | 0.750 | −109.2 | 0.650 | **NaN** | 1.0 | 324 % | 1.12 |
| hps02 | theta | log1p | 0.723 | −115.2 | 0.658 | **NaN** | 1.0 | 398 % | 1.25 |
| hps03 | theta | asinh | 0.734 | −112.0 | 0.638 | **NaN** | 0.91 | 373 % | 1.22 |
| hps04 | **hybrid** | zscore | **0.9963** | **+0.223** | **0.328** | **0.436** | **0.0** | **16.2 %** | **0.017** |
| hps05 | **hybrid** | log1p | **0.9963** | **+0.224** | **0.339** | **0.439** | **0.0** | **16.3 %** | **0.017** |
| hps06 | **hybrid** | asinh | **0.9963** | **+0.227** | **0.336** | **0.439** | **0.0** | **16.3 %** | **0.017** |

Hybrid backbone (deterministic, all hps04–06 seeds): `backbone_rho_median = 0.048`,
`backbone_rho_max = 0.559` (< 1 ⇒ unconditional contraction). Theta companions:
`analytic_gain = 47.1`, `q_to_h_amp ≈ 20–24`.

**Per-gauge `river_h` (free rollout, hps04_s01 hybrid vs hps01_s01 theta; std ratio =
std(pred)/std(truth), the anti-collapse check):**

| gauge | truth σ | theta: pred σ / ratio / hNSE | hybrid: pred σ / ratio / hNSE |
|---|---|---|---|
| node1 (outlet) | 0.535 | 2.81 / 5.26 / −27.9 | **0.807 / 1.51 / +0.51** |
| node74 | — | — / 4.3 / −26 | **— / ~1.1 / +0.97** |
| node183 | 0.169 | 0.727 / 4.31 / −26.0 | **0.201 / 1.19 / +0.92** |
| node48 (headwater) | 0.117 | 9.02 / 76.8 / −5898 | 1.04 / 8.85 / −69.5 |

**Per-gauge `river_q` (hybrid, continuity readout, hps04_s01):** outlet qNSE 0.941 / peak
ratio 0.74 / min 3.68 (≥0); node74 0.991 / 0.86; node48 0.999 / 0.96. q is the best in the
series and physically non-negative everywhere.

**FINDINGS:**
1. **✔✔ `muskingum_continuity` RESOLVES the `river_h` binding failure** — the first positive
   `river_h` NSE in the entire E-series (spatial-median +0.22 vs theta ≈ −112), with GENUINE
   dynamic range (per-gauge std ratio 1.2–1.5 vs theta's 4–5 over-dispersion). This is real
   tracking, not a less-degenerate collapse: positive NSE + std ratio ≈ 1 + finite
   past-horizon rollout all agree (the three independent checks the E11/E12 collapse-vs-skill
   gotchas demand). Outlet hNSE +0.51, node74 +0.97, node183 +0.92.
2. **✔ q (now the out-of-loop continuity readout) is the best ever AND physically ≥0** —
   pooled KGE 0.9963; per-gauge qNSE 0.94–0.999, peaks 0.74–0.96, min pred ≥ 0. Carrying `h`
   instead of `q` did not cost q; it improved it.
3. **✔ the structural stability claim is empirically validated** — ρ̂ = 0.33 < 1 (one-step
   contraction), backbone ρ median 0.048 / max 0.56 < 1, `fixed_val_rmse` FINITE (0.44) past
   the training horizon where every theta cell is NaN, and `frac_gt2 → 0` (the chronic
   downstream over-shoot that plagued E11–E13b is GONE). `volume_pbias` 16 % (vs 255–400 %),
   `mb_residual_rms` 0.017 (vs 1.1–1.26). Near-deterministic across seeds (std ~1e-4).
4. **✖ Feature 2 (nonlinear inflow normalization) is INERT — a CLOSED lever.** Within each
   formulation, zscore/log1p/asinh are indistinguishable: hybrid `river_h_nse`
   0.2233/0.2235/0.2267, pooled_kge 0.99630/0.99631/0.99630, backbone & residual
   byte-identical; the theta spread (−109 to −115) is pure seed noise with no scheme trend.
   The encoder-only inflow pre-transform does nothing here.
5. **⚠ One remaining weak spot — headwater over-dispersion.** The smallest-catchment
   headwater `node48` h still over-disperses (hNSE −69, std ratio 8.85) — but 9× better than
   theta's 77× explosion (and note this gauge no longer flatlines, as it did pre-R5b;
   it now over-disperses). Small-catchment flashy storage dynamics are the next frontier.
6. **Metric-disagreement caveat (do NOT misread).** The hybrid's `final_val_loss` 7.86 ≫
   theta's 0.13 is NOT a regression: the hybrid CARRIES `h`, so the normalized composite
   val-loss is in different units and dominated by a different channel (q is an indirect
   readout). Deployed free-rollout skill — KGE 0.996, positive river_h NSE, finite rollout —
   is the verdict. (Same class as the E13 "pooled_kge good while val_loss NaN" gotcha.)

**RECOMMENDATIONS:** ADOPT `mb_formulation = "muskingum_continuity"` (`mb_residual_bound =
0.5`) as the new working base — it resolves the top open binding failure (`river_h`,
PROPOSED item 1/2 of the E12b/E13b era) that scaling/floor/schedule knobs never could, while
improving q and stability simultaneously. Drop the inflow-normalization lever (feature 2,
inert). Next: (A) full-length multi-seed confirmation with LR re-autotuned on the h-carrying
landscape; (B) redeploy on the full `sava_v081` basin (rebuild E14 on the hybrid); (C) the
headwater-depth attack.

## E13b — σ-hardened DEPTH ladder (clean re-run of E13, TODO §1b base), 3 cells × 2 seeds — `sava_small_v081_e13b_depth_floored`

**NAME:** the E13 depth ladder re-run on the σ-HARDENED base so the schedule can be read
without the per-node-σ_h contamination that spoiled E13. Same design (3 whole-table cells ×
2 seeds = 6 runs; every cell 6 phases × 50 ep = **300 total**; only the deepest horizon
varies 10/20/30; `eval_horizon = 30`). Base deltas vs E13: **σ floors** `mb_sigma_h_floor
= 2.5`, `mb_sigma_q_floor = 0.002`; **LR `lr_start = 2.58e-4`, `grad_clip = 10`** (reused
from E12b — **E13b's own autotune FAILED**, so the E12b-tuned values were used instead; both
sit on the same σ-hardened base so this is a sound substitution). Smooth floor OFF (as E13).

**SUMMARY (per-cell, 2-seed; free-rollout = deployed daterange, fixed = 30-step anchors):**

| cell | max_h | nhz | pooled KGE | outlet q_rmse (free) | q peak (free) | `frac_gt2` (fixed) | `fixed_val_rmse` | `river_h_nse` | `final_amp` | train_loss |
|---|---|---|---|---|---|---|---|---|---|---|
| hps01 | 10 | 11 | 0.897 ± 0.014 | 11.3–13.8 | 0.82–0.94 | 1.0 | 1.6e5 | −5.28 | 12.6 | 0.031 |
| hps02 | 20 | 21 | 0.951 ± 0.006 | 7.1–8.0 | 0.85–0.94 | 1.0 | 5.7e12 | −5.28 | 14.3 | 0.030 |
| hps03 | 30 | 31 | 0.931 ± 0.018 | 8.8–10.1 | 0.74–0.89 | **0.70 ± 0.02** | **7.4** | −6.70 | 14.9 | 0.5–1.4 |

**Phase-1 (horizon-1, depth knob INACTIVE) contamination check** — the E13 process lesson:

| cell | nhz | phase-1 `grad_norm` median | phase-1 `val_h_1step` median |
|---|---|---|---|
| hps01 | 11 | 1.9–2.2 ✓ | 2.7 ✓ |
| hps02 | 21 | 1.6–1.8 ✓ | 6800 ✗ |
| hps03 | 31 | 582–756 ✗ | 8000 ✗ |

**FINDINGS:**
1. **Deployed free-rollout q is good and roughly depth-INVARIANT** (KGE 0.90/0.95/0.93,
   outlet q RMSE 7–14, peak ratio 0.74–0.94). Schedule stays orthogonal to the q operator —
   RE-CONFIRMS E8/E10/E13. Mid-depth (max20) has the best q RMSE but within seed noise.
2. **NEW — partial CORRECTION of E13's "deeper is worse for stability".** The deepest cell
   (max30, trained AT the eval horizon) is the ONLY one that bounds the FIXED-horizon 30-step
   over-shoot: `frac_gt2` 1.0 → 1.0 → **0.70** (tight std 0.02, both seeds), `fixed_val_rmse`
   1.6e5 / 5.7e12 → **7.4** (finite). E13 saw the deep cell go NaN — that was the σ_h
   contamination, not a genuine depth effect. **BUT** the gain is tautological (training on the
   30-step rollout optimises the 30-step endpoint), does NOT transfer to the deployed free
   rollout (q already good everywhere), and costs the 1-step loss (train_loss 0.03 → 0.5–1.4,
   val_loss → 4.6) and `river_h` (NSE −5.28 → −6.70). So it is not a useful lever.
3. **`river_h` is STILL broken at every depth** — headwater `node48` exact dead-flat 0.0 (all
   cells), outlet h explodes 15–72 m (truth 2.84). Deepening is NOT the `river_h` lever.
   RE-CONFIRMS. (`river_h` needs the MB reformulation, not scheduling.)
4. **⚠ σ-floor 2.5 is INCOMPLETE for the deepest window.** It decontaminated the TRAINING
   `grad_norm` for nhz ≤ 21 (phase-1 grad 1.6–2.2, vs E13's 143000) — a big win — but the
   deepest window (nhz 31) STILL blows up in phase 1 (grad 582–756, max ~2e5–4e5), and the
   VALIDATION h-channel metric `val_h_1step` still scales with the window length (2.7 → 6800 →
   8000 for nhz 11/21/31) at every depth, even where the training grad is fine. So the deep
   cell trained partly-unstably (its numbers carry a residual-contamination asterisk), and the
   window-invariance of the h-channel metric is not fully restored. **Owed:** a higher σ_h floor
   (or a window-invariant h-loss renormalisation) if the deepest cell is ever needed clean.
5. **⚠ ROOT CAUSE of "deeper looks unstable even in phase 1" — the train/val/test SPLIT is
   window-length-dependent, NOT a phase-1 depth effect.** `nhorizon = max(steps)+1`, and
   `make_horizon_dataset` (src/preprocess.jl) splits the **sliding-WINDOW list** by fixed
   FRACTION (0.7/0.2/0.1), temporally, no shuffle. That partition is computed once from the
   deepest horizon and is FIXED for the whole run, so phase 1 already trains/validates on the
   deep schedule's split. Because the window list is shorter for longer windows, the 70% mark
   maps to an EARLIER calendar boundary (train-end step 6640 → 6633 → 6626 for nhz 11/21/31).
   A hard high-h flood regime sits right at that ~70% boundary, so deepening the schedule slides
   it from the training side to the validation side:
   - **nhz 11:** flood regime in TRAIN → model fits it → train_h low (2.5) AND val_h low (2.7).
   - **nhz 21:** boundary slid the regime into VAL → held-out, unfittable → **val_h explodes
     (6800) while TRAINING stays perfectly healthy (train_h 2.5, grad 1.8)**. This is a
     VALIDATION-METRIC ARTIFACT, not unstable optimisation. (val_h ≈ 4560 already at epoch 1 on
     the near-untrained model ⇒ target-magnitude-driven, i.e. data, not divergence.)
   - **nhz 31:** the regime straddles the boundary → deep in val (7600) AND the training tail now
     sits on the hard transition, destabilising the 1-step optimisation itself (train_h/grad
     spike, spiky epoch-to-epoch: ep1 2910, ep2 247, ep8 24, ep10 4480 — reproducible both seeds).
   The h-channel is uniquely susceptible because ÷σ_h-normalised targets have enormous dynamic
   range, so a flood transition that is mild in q-units is a huge excursion the instant it lands
   in an unfit split. **So "deeper = more unstable early" is really "deeper = a different, more
   adversarial train/val partition", amplified by σ_h scaling — the curriculum depth does nothing
   during phase 1.** q is untouched at every depth (train q ≈ 0.021, val q ≈ 0.018), confirming
   this is h-channel-only. **Owed (fix):** pin the split by CALENDAR DATE (independent of
   nhorizon) rather than by window-list fraction, so all schedule depths train/validate on the
   same regime; the current fixed-fraction split is a knife-edge at the flood boundary.

**RECOMMENDATIONS:** the curriculum schedule is NOT a lever for the binding failures
(`river_h`, deployed-rollout q over-shoot). Train-to-eval-horizon only buys a bounded
fixed-horizon-30 q at the cost of 1-step accuracy and h — do not adopt it as a fix. Keep the
E12b working base (σ floors + retuned LR). If a *fully* clean deep-window read is ever needed,
raise `mb_sigma_h_floor` and/or make the h-channel loss window-invariant first. The top
priority is unchanged: the MB REFORMULATION for `river_h` (B/C-hybrid,
notes/mass_balance_formulations.md).

## E13 — budget-controlled curriculum-DEPTH ladder (supersedes E8), 3 cells × 2 seeds — `sava_small_v081_e13_schedule_depth`

**NAME:** 3 schedule cells (whole-table override) × 2 seeds = 6 runs. Every cell =
6 phases × 50 epochs = **300 total** (fixes E8's dilution confound: constant budget
AND constant epochs-per-phase); only the deepest horizon varies. Base = E11-adopted
(pushforward, tf=0, MSE, q≥0 floor, mb_theta=1, per-node σ default, `log_upstream_area`,
**smooth floor OFF**), stale LR 1.3457e-4. `eval_horizon = 30`, so the cells are a
train/eval-gap ladder:

| cell | steps | max horizon | eval gap |
|---|---|---|---|
| hps1 (control) | [1,2,4,6,8,10] | 10 | 3.0× |
| hps2 (mid) | [1,2,5,10,15,20] | 20 | 1.5× |
| hps3 (deep) | [1,2,5,10,20,30] | 30 | 1.0× |

**SUMMARY — per-run (seed chaos + contamination make aggregates useless; read per-run):**

| run | outlet q RMSE | q peak ratio | pooled KGE | outlet h_max (truth 2.8) | outlet h std-ratio | final_amp | fixed_val_rmse | frac_gt2 | final_val_loss |
|---|---|---|---|---|---|---|---|---|---|
| hps1-s01 | 9.48 | 0.81 | 0.972 | 22.3 | 4.4 | 11.7 | 47782 | 1.0 | 0.054 |
| hps1-s02 | 9.09 | 0.84 | **−38.1** | 13.2 | — | 13.1 | 1688 | 0.906 | 0.085 |
| hps2-s01 | — | — | 0.964 | — | — | **86** | 7678 | 1.0 | 6.6e7 |
| hps2-s02 | — | — | 0.970 | — | — | **210** | 20.8 | 0.81 | 1.9e5 |
| hps3-s01 | 10.3 | 0.80 | 0.951 | 35.3 | 9.1 | **207** | NaN | 1.0 | NaN |
| hps3-s02 | 8.56 | 0.82 | 0.949 | 25.7 | 10.6 | **116** | NaN | 0.0 | NaN |

**IMPROVEMENTS (evidence):**
- **None attributable to depth.** The deployed outlet q is uniformly good and
  **depth-invariant** (RMSE 8.5–10.3, peak ratio 0.80–0.84 across all depths) — the one
  clean, robust readout. This is a (negative) *answer*, not an improvement.

**DEGRADED / FAILURE MODES (evidence):**
- **Deepening makes `river_h`/stability monotonically WORSE.** Outlet h over-shoot grows
  with depth (std ratio 4.4 → 9.1–10.6, h_max 22 → 35 m), `final_amp` explodes 12 → ~90 →
  ~200, curriculum `val_rollout` diverges harder (hps1 <0.1 → hps2 1e5–1e7 → hps3 NaN).
- **`river_h` is broken at every depth (floor OFF):** downstream explodes (outlet h_max
  13–35 m vs truth 2.8), headwater `node48` flatlines (std=0) — the raw E11 failure mode,
  confirming E12's "bounded downstream" was purely the 2.0 m clamp artifact.
- **The 30-step eval is seed-chaotic / diverged:** `frac_gt2` {1.0,0.91}/{1.0,0.81}/{1.0,0.0},
  `fixed_val_rmse` NaN for the deepest cell. The eval-gap-closing hypothesis is unsupported
  (faint one-seed hints — hps2-s02 fixed_rmse 20.8, hps3-s02 frac_gt2 0 — sit against a
  diverged paired seed; noise).

**⚠ CONTAMINATION (evidence — why E13 can't cleanly answer the depth question):**
- The h-channel loss **explodes with dataset window length**, present in **phase 1**
  (horizon-1, where the nominal depth knob is inactive): `val_h_1step` median 2.9 → 7.8e6 →
  1.5e7 as nhorizon (= max steps + 1) goes 11 → 21 → 31; `val_q_1step` is identical (~0.022)
  across all. The deepest cell's **training** grad_norm blows up from epoch 1 (phase-1
  median 4.5 → 9.3 → **143000**). This is the per-node-σ_h instability (σ_h spans 0.031–68.9;
  the h-loss divides by σ_h,i, so tiny-σ_h nodes get ~1/σ_h² weight), the SAME base issue
  flagged after E12 — not a rollout-depth effect, but mechanically entangled because deeper
  ⇒ longer window ⇒ (via the σ_h bug) bigger h-loss.

**HYPOTHESES:**
- *(evidence)* **Schedule depth is orthogonal to the deployed q rollout** (flat outlet q
  across 10/20/30) — consistent with E8/E10 (schedule ≠ the q-operator lever). E13 fixes
  E8's confound and still finds deepening neutral-to-negative, so E8's "deeper is a net
  negative" direction survives de-confounding.
- *(evidence)* **Deepening does not contract `amp` — it inflates it** (12 → ~200), refuting
  the "deeper supervision closes the eval gap / contracts the flux-accumulation amp" idea.
- *(speculation → engineering test)* The window-length × h-loss explosion is a per-node-σ_h
  artifact (tiny σ_h + validation-window composition), not physics; hardening the base
  (σ_h floor + LR retune) should remove it and is required before a clean depth re-run.

**PROCESS LESSON:** when the nominal knob (curriculum depth) co-varies with a hidden
quantity (dataset window length / nhorizon), a monotone trend can be the hidden quantity's
artifact. Check whether the effect already appears in **phase 1**, where the nominal knob
is inactive — here it did, unmasking the σ_h contamination.

**RECOMMENDATIONS:** do NOT pursue deeper schedules as a `river_h`/stability fix (worse h,
orthogonal q). Before any clean depth re-run, HARDEN the per-node-σ base: (a) floor/winsorize
σ_h per node; (b) re-tune the LR on the new normalization. The binding `river_h` failure needs
the MB reformulation (B/C-hybrid), not scheduling. If a deep schedule is ever combined with
supervision, pair it with `pushforward_tf_weight > 0` (E13×E9 cross) — not swept here.

## E12b — σ-hardened re-run of E12 (TODO §1b: per-node σ floors + LR retune), 5-seed — `sava_small_v081_e12b_pernode_floored`

**NAME:** re-run of E12 on the σ-HARDENED base, single fixed config × **5 seeds**
(`[hparsearch].repetitions = 5`, empty search space). Base = E12 config with three §1b
deltas: (1) **per-node σ floors** `mb_sigma_h_floor = 2.5`, `mb_sigma_q_floor = 0.002`
(≈ each channel's train-split p5; `mb_sigma_inwater_floor = 0` — forcing input, no loss
path); (2) **`mb_smooth_h_floor = true`** now with the FIXED `_nonnegative_floor`
(numerically-stable softplus, no 2.0 m positive cap); (3) **LR re-autotuned** on this
normalization → `lr_start = 2.58e-4` (~2× the stale 1.3457e-4), `lr_final = 2.58e-6`,
`grad_clip = 10.0` (up from 1.0; healthy grad norm is larger on the hardened base). All
else held from E12 (`[1,2,5,8,10]×50 = 250` ep, 8×64/mlp2, pushforward, tf=0, MSE,
mb_theta=1, q≥0 floor).

**SUMMARY (5-seed mean ± std):**

| metric | E12b | E12 (clamp-confounded) |
|---|---|---|
| pooled KGE | 0.745 ± 0.268 (4/5 seeds 0.83–0.89; s01 outlier 0.27) | 0.940 ± 0.029 |
| `final_amp` | 11.29 ± 1.01 | 9.38 ± 1.01 |
| `river_h_nse` | −5.27 ± 0.14 | −4.34 |
| `peak_ratio_frac_gt2` | 1.0 | 0.925 |
| `fixed_val_rmse` | huge/NaN (6e8 … 6e14) | 24.6 (the CAP artifact) |
| phase-1 `grad_norm` median | **1.6–2.2** | (E13 deep cell 143000) |
| overall `grad_norm` median | **~22–23** (E11 band) | E12 85–240 |

**PER-GAUGE free-rollout (representative seed s04; consistent across all 5):**

| gauge | h std ratio | h_pred_max (truth) | pinned @2.0 | q std ratio | q NSE |
|---|---|---|---|---|---|
| node1 (outlet) | 4.33 | 22.3 (2.84) | **0/222** | 1.07 | 0.69 |
| node74 | 2.67 | 4.06 (0.96) | 0/222 | 0.99 | — |
| node152 | 0.36 | 1.88 (3.64) | 0/222 | 1.02 | — |
| node183 | 2.90 | 3.41 (0.57) | 0/222 | 1.03 | 0.97 |
| node48 (headwater) | **0.00** | **0.0** (0.98) | 0/222 | 0.80 | 0.65 |

**FINDINGS:**
1. **§1b σ-floor fixed the gradient inflation (the stated goal).** Phase-1 (horizon-1,
   where E13 first showed the blowup) `grad_norm` median is **1.6–2.2** for every seed vs
   E13's contaminated deep cell 143000; overall median grad **~22–23**, back in the E11
   healthy band (E12 was 85–240). The tiny-σ_h landmine is gone. This UNBLOCKS the queue.
2. **The 2.0 m clamp fix is confirmed and retroactively convicts E12.** The outlet
   `river_h` is **0/222 pinned at 2.0** in all 5 seeds (E12: 105/222 at exactly 2.0); with
   the cap gone h explodes to 12–25 m (truth 2.84). So E12's "boundedness / finite
   fixed_val_rmse 24.6" WAS the cap, not skill — as the correction predicted.
3. **`river_q` survives un-clamping.** 4/5 seeds pooled KGE 0.83–0.89 (s01 = 0.27 is the
   documented seed chaos, an upstream divergence — its outlet q is still fine), per-gauge q
   NSE 0.65–0.97, q std ratios ≈1.0. No structural q regression from removing the clamp.
4. **`river_h` is STILL degenerate at both ends — σ-floor is necessary-not-sufficient.**
   Headwater `node48` is an **exact dead-flat 0.0** (std=0, every seed) EVEN WITH the fixed
   smooth floor (the collapse is upstream of the floor — the decoder drives pre-floor h
   strongly negative); downstream over-disperses and explodes (outlet std ratio 3.8–5.2).
   `frac_gt2 = 1.0`, `river_h_nse` −5.27. The σ floors + smooth floor did NOT give h skill.

**RECOMMENDATIONS:** ADOPT the σ floors (`mb_sigma_h_floor = 2.5`, `mb_sigma_q_floor =
0.002`) + the re-autotuned LR (`lr_start ≈ 2.58e-4`, `grad_clip = 10`) as the new working
base — §1b is DONE and the gradient landmine + clamp confound are both cleared. `river_h`
remains the top open binding failure and needs the **MB REFORMULATION** (h not
slaved-then-floored from q; B/C-hybrid, notes/mass_balance_formulations.md), NOT more
scaling/floor knobs. E13b (σ-hardened depth ladder) can now read the schedule cleanly.

## E12 — MB-invasive per-node σ + smooth h-floor (TODO §1a), 5-seed — `sava_small_v081_e12_mb_pernode`

> **⚠ CORRECTION (2026-09-19): the `mb_smooth_h_floor` arm was BUGGY — it hard-capped
> `river_h` at `softness·40 = 2.0 m` (softplus overflow guard clamped the positive side).
> The "no explosion / finite fixed RMSE / bounded downstream h" results below are largely
> that CAP, not real stability. Bug fixed (`_nonnegative_floor`); E12 must be re-run with
> the corrected floor (or floor OFF) before crediting any stability gain. See the E12
> correction paragraph in the banner above.**

**NAME:** single fixed config replicated over **5 seeds** (`[hparsearch].repetitions
= 5`, seeds 1–5, empty search space = 1 combo). Base = the E11-adopted config
(pushforward, tf=0, MSE, q≥0 floor, mb_theta=1, log1p statics + area-normalised
inwater + `log1p(upstream_area)`, 8×64/mlp2, `[1,2,5,8,10]×50 = 250` epochs, lr
1.3457e-4). **Two deltas vs E11:** (1) **per-node (μ_i,σ_i)** normalization for
`river_q`/`river_h`/`river_inwater` (train-split-only fit), now the default; (2)
**`mb_smooth_h_floor = true`** (`mb_h_floor_softness = 0.05`) — a softplus h-floor
replacing the hard `max(0,·)`.

**SUMMARY (5-seed mean ± std; E11 reference in brackets):**

| metric | E12 | E11 |
|---|---|---|
| pooled KGE | **0.940 ± 0.029** | 0.919 ± 0.033 |
| pooled pbias | ~0 (−4.1…+6.1) | ~0 (−4.3…+8.5) |
| pooled peak_ratio | 0.92–1.07 | 0.86–0.97 |
| `final_amp` | 9.38 ± 1.01 | 6.65 ± 0.78 |
| `final_mb_gain` | 46.25 (det.) | 22.89 (det.) |
| `fixed_val_rmse` | **24.6 [11.8, 38.3], all finite** | ~1e9 / NaN (diverged) |
| `fixed_horizon frac_gt2` | 0.925 ± 0.028 | 1.0 |
| `river_h` spatial NSE | −4.34 ± 0.05 | −4.64 (meaningless — see below) |

**Per-gauge free-rollout `river_h` (E12 mean → E11):**

| gauge | std(pred_h)/std(truth_h) | h RMSE |
|---|---|---|
| outlet `node1` | 1.37 [1.01, 1.67] → 5.92 | 1.02 → 3.10 |
| `node74` | 1.61 [0.20, 2.30] → 3.66 | 0.52 → 0.85 |
| `node152` | 0.36 [0.17, 0.48] → 0.75 | 1.38 → 1.32 |
| `node183` | 1.58 [1.13, 2.08] → 0.96 | 0.34 → 0.29 |
| headwater `node48` | **0.00 [0, 0] → 0.00** | 0.196 → 0.196 |

**IMPROVEMENTS (evidence):**
- **`river_q` further improved.** Pooled KGE 0.919→**0.940** (best-in-series), pbias
  centered, peak_ratio 0.92–1.07; outlet q RMSE ~12.1→~10.7; headwater `node48` q RMSE
  0.088 (tracks every peak, pred-vs-truth on the diagonal). q std ratios ~0.85–1.01 at
  every gauge.
- **Rollout boundedness — the real stability win.** `fixed_val_rmse` went from ~1e9
  (E11 diverged) to **24.6 [11.8, 38.3], finite for all 5 seeds**; `frac_gt2` 1.0→0.925.
- **Downstream `river_h` no longer explodes.** Outlet std ratio 5.92→1.37, h RMSE
  3.10→1.02; the E11 blow-up to 10+ is gone.

**DEGRADED / FAILURE MODES (evidence — the primary goal missed):**
- **Headwater `river_h` STILL an exact dead-flat 0.0.** `node48` std(pred_h)=0.000 all
  5 seeds (pred min=max=mean=−0.0) while truth swings 0.1–1.0 — UNCHANGED from E11.
  Per-node σ did not give it dynamic range. **The primary E12 success criterion FAILED.**
- **Downstream `river_h` has no skill.** The outlet "ratio 1.37" is a **rail-to-rail
  0↔2 bimodal square wave** (pinned at the ~2.0 ceiling for months, then bouncing 0↔2;
  pred-vs-truth railed at 0 and 2, no correlation) — bounded, not tracking.
- **Smooth floor did not reduce firing.** `frac_h_raw_neg` ROSE: network 0.62→0.69,
  node median 0.74–0.78, p90≈1.0, node_max=1.0 at node idx 7 all seeds.
- **`amp`/`mb_gain` did not drop** (6.65→9.38, 22.9→46.25).

**HYPOTHESES:**
- *(evidence)* Per-node σ + smooth floor is **necessary-but-not-sufficient** — exactly
  TODO §1a's stated prediction. It addresses representation/boundedness (bounds the
  downstream explosion, finite fixed RMSE) but not skill: the headwater stays floored
  and the outlet becomes a bounded square wave.
- *(evidence)* The `mb_gain` 22.9→46.25 rise is a **diagnostic-definition artifact**,
  not real 2× destabilization: it's the per-node θ·dt·σ_q/σ_h aggregate inflated by the
  stiffest node (idx 7, floors 100%), while the *actual* free-rollout fixed RMSE DROPPED
  1e9→24. Per §1a's mechanism test, amp/mb_gain not dropping ⇒ per-node σ did not help
  the flux-accumulation amp.
- *(speculation → next test)* Root cause is structural: `river_h` is **slaved to q** via
  the mass balance and chronically **over-drained** (floor fires ~70% of node-steps), so
  scaling/floor knobs can only bound it. The fix is the **B/C-hybrid MB reformulation**
  (h not derived-then-floored from q; notes/mass_balance_formulations.md).

**PROCESS LESSON:** a std ratio ≈ 1 is **NOT** proof of skill — a bounded rail-to-rail
oscillation fakes it (just as a degenerate flatline faked a "good" NSE in E11). Always
view the free-rollout timeseries **and** the pred-vs-truth scatter per gauge.

**RECOMMENDATIONS:** adopt **per-node σ** (clear q + boundedness win) as the base; keep
**`mb_smooth_h_floor` OFF** until an A/B credits it (its contribution is bundled and floor
firing rose); make **`river_h` via the MB reformulation** the top priority (item 1 above);
E13 (schedule-depth) can proceed on the per-node-σ base with the smooth floor off.

## E11 — distribution/physics-aware feature scaling (TODO §1), 5-seed — `sava_small_v081_e11_normalization`

**NAME:** single fixed config replicated over **5 seeds** (`[hparsearch].repetitions
= 5`, empty `search_space` ⇒ 1 combo × seeds 1–5; runs `…_hps01_s01…s05`, aggregate
`…_hps_summary.{csv,toml}` with mean/std/min/max). The new distribution/physics-aware
feature scaling (TODO §1, now default): **log1p-then-z-score** the skewed statics
(`river_slope`/`width`/`depth`/`length`), **area-normalise** `river_inwater` like
`river_q`, **train-split-only** stats, **plus** `include_log_upstream_area = true`
(extra `log1p(upstream_area)` static channel; `n_params` 75009 → 75073, +64). Applied
to the established pure-pushforward base (`rollout_grad = pushforward`, `tf = 0`,
`noise = 0`, MSE, `peak_lambda = 0`, `mb_theta = 1`, `lr = 1.3457e-4`,
`h_loss_scale = increment`, `[1,2,5,8,10]×50 = 250` ep, 8×64 / mlp 2, q≥0 floor).
Config:
[experiments/sava_small_v081_e11_normalization/config.toml](../experiments/sava_small_v081_e11_normalization/config.toml).

> **CORRECTION (2026-09-18):** my first-pass verdict claimed the new scaling *fixed*
> `river_h` (spatial NSE −118 → −4.6, "~25× win", node48 "87× better"). **Reading the
> deployed free-rollout timeseries showed that is wrong.** The NSE gain is a
> *failure-mode change*, not skill: `river_h` collapses to a near-constant at upstream
> nodes and over-shoots downstream. The `river_q`/KGE/amp results below are correct and
> a genuine win; the `river_h` "win" is retracted. Entry updated accordingly.

**SUMMARY — a real `river_q`/KGE win; `river_h` is NOT fixed (the aggregate NSE
misled).** The new scaling genuinely improves the discharge side: **pooled KGE is the
best of the whole series (0.919 ± 0.033)**, the chronic over-prediction is gone
(pbias ≈ 0 / mildly negative), q tracks peaks at every gauge (std(pred_q)/std(truth_q)
≈ 0.8–1.1), and `amp` is unchanged (6.65 ± 0.78, as designed — q/h stay linear
z-score). **But `river_h` is not fixed.** Its spatial NSE moved −118 → −4.64, yet the
timeseries reveal this is a *degenerate* prediction, not skill: at **upstream** nodes
the model outputs a **near-constant** `river_h` (std(pred_h) = **0.000** at headwater
`node48` in all 5 seeds — a flat line; `node183` mean 0.04 vs truth 0.23), which gives
small absolute error only because the truth there is small; at **downstream** nodes
(outlet, node74) `river_h` **over-shoots / oscillates** (std ratio 3–8, spiking to 10+
vs truth ~1–2). The old base's node48 h RMSE 17.08 was an *exploding* seed, so the
earlier "87×" improvement merely compared a flatline to an explosion. `river_h`
remains an **open binding failure**: the normalization changed its failure mode
(upstream collapse instead of network-wide explosion), it did not teach it the
dynamics. **The catch:** the stiff fixed-horizon 30-step rollout **still diverges for
every seed** (`frac_gt2 = 1.0`, `fixed_val_rmse` ∈ {NaN, NaN, 9.7e5, 1.5e9, 4.3e9}).

**Five seeds (mean ± std; deployed daterange rollout, outlet = node1_r1, true peak 122.4):**

| metric | mean ± std | per-seed (s1…s5) |
|---|---|---|
| **pooled KGE** (river_q) | **0.919 ± 0.033** | 0.865, 0.932, 0.916, 0.952, 0.930 |
| pooled pbias | +0.2 avg | 8.5, −3.5, −4.3, −1.8, −3.7 |
| pooled peak_ratio | 0.92 | 0.895, 0.920, 0.859, 0.974, 0.943 |
| `river_q` spatial NSE (med) | 0.975 | 0.976, 0.979, 0.970, 0.973, 0.977 |
| **final_amp** | **6.65 ± 0.78** | 6.74, 7.76, 5.55, 6.64, 6.57 |
| `river_h` spatial NSE (†degenerate) | −4.64 ± 0.27 | −4.67, −4.31, −4.87, −4.91, −4.42 |
| val_h_1step | 3.2 | 3.35, 2.42, 3.98, 3.82, 3.97 |
| val_q_1step | 0.12 | 0.096, 0.056, 0.184, 0.130, 0.140 |
| best_epoch | — | 18, 8, 19, 184, 34 |
| **fixed_val_rmse** | seed-chaotic | NaN, NaN, 9.7e5, 1.5e9, 4.3e9 (frac_gt2 = 1.0 all) |

† The `river_h` NSE −4.64 does **not** mean skill — see the per-node dynamic-range
table below; the prediction is a near-constant upstream and over-shoots downstream.

**`river_h` dynamic-range check — std(pred_h) ÷ std(truth_h), per gauge (5-seed):**

| gauge (upstream→down) | h std ratio (mean) | pred_h behaviour | q std ratio |
|---|---|---|---|
| node48 (headwater) | **0.00** | pred std is exactly 0 all 5 seeds — a dead constant | ~0.84 |
| node183 | 0.96 | flat ~0 + spurious spikes; mean 0.04 vs truth 0.23 (under) | ~0.98 |
| node152 | 0.75 | mixed / under-dispersed | ~1.0 |
| node74 | 3.66 | over-shoot / oscillation | ~0.95 |
| outlet (node1) | 5.92 | wild oscillation, over-shoots to 10+ (truth ~1–2) | ~0.99 |

A good prediction has ratio ≈ 1. `river_h` is degenerate at BOTH ends (collapsed
upstream, over-dispersed downstream); `river_q` is well-scaled everywhere. The
per-gauge h *RMSE* looks "better" upstream only because a flatline near small truth has
low absolute error — do not read it as skill. (`river_q` per-gauge RMSE unchanged vs
old: outlet 12.28 → 12.09 ± 1.24; node74 0.50 → 0.55; node152 0.18 → 0.21.)

**IMPROVEMENTS.**
- **Best pooled KGE of the series (evidence — the real win).** 0.919 ± 0.033 (vs
  0.836–0.875 old base); PBIAS collapses from chronic over-prediction to ≈ 0 (mildly
  negative on 4/5 seeds). Outlet peak ratio 0.86–0.97. `river_q` tracks peaks at every
  gauge (std(pred_q)/std(truth_q) ≈ 0.8–1.1) and per-gauge q RMSE is unchanged vs old.
- **`amp` unchanged / slightly lower (evidence — the designed sanity check).**
  6.65 ± 0.78 vs 7.2–7.7. q/h stay linear z-score, so the scaling does NOT touch the
  amplification mechanism — the q/KGE gain is a feature-conditioning gain.
- **1-step h numerically lower (evidence, but see caveat).** `val_h_1step` ~3.2 (was
  8.6–9.3), consistent with the old base *exploding* on h rather than the new model
  being skilful on h — the free-rollout h is degenerate (below).

**DEGRADED / FAILURE MODES.**
- **`river_h` is NOT fixed — the aggregate NSE is a degenerate artifact (evidence —
  the key correction).** Spatial NSE −118 → −4.64 looks like a 25× win but the
  timeseries show the prediction is degenerate: **upstream** `river_h` collapses to a
  **near-constant** (std(pred_h) = 0.000 at `node48` in all 5 seeds; `node183` mean
  0.04 vs truth 0.23) and **downstream** it **over-shoots / oscillates** (std ratio 3–8
  at outlet/node74, spiking to 10+ vs truth ~1–2). The low upstream h RMSE is just a
  flatline near small truth. The old base's node48 h RMSE 17.08 was an exploding seed,
  so the earlier "87×" was a flatline-vs-explosion comparison. `river_h` remains an
  open binding failure.
- **Stiff fixed-horizon rollout still diverges (evidence).** `frac_gt2 = 1.0` all
  seeds; `fixed_val_rmse` {NaN, NaN, 9.7e5, 1.5e9, 4.3e9}. The outlet flux-accumulation
  explosion (`amp≈7`, `mb_gain≈22`) is untouched.

**HYPOTHESES.**
- *(evidence)* The new scaling genuinely improves `river_q` conditioning (best KGE,
  pbias≈0, well-scaled q at every node) at no cost to `amp` — the discharge side of
  the model is better conditioned.
- *(evidence)* `river_h` is derived analytically from q; q varies fine at the headwater
  (std ratio ~0.84) yet the derived h is a constant (std 0.000). So the h collapse is a
  **structural h(q)-derivation / decoder-scaling** problem (the analytic map saturates
  or floors at low flow), NOT a feature-conditioning problem — which is why the input
  scaling didn't help h.
- *(speculation)* Fixing h will need an **MB-invasive change to the h derivation / q-h
  rescaling** (per-node σ, or θ\*=σ_h/(dt·σ_q); mass_balance_stability_notes §4), the
  same family of change needed for the downstream over-shoot / flux-accumulation amp.

**RECOMMENDATIONS.**
1. **Adopt the new feature scaling (incl. `include_log_upstream_area = true`) for the
   `river_q`/KGE gain** (best-in-series, seed-robust, no `amp` cost). But do NOT record
   `river_h` as fixed — it is not.
2. **`river_h` is now the clearest open problem, and it is a decoder/derivation issue,
   not a feature issue.** Investigate the analytic h(q) map (why it collapses to a
   constant at low flow) and an MB-invasive q/h rescaling; this likely also addresses
   the downstream over-shoot and the stiff-anchor flux-accumulation divergence.
3. **Optional A/B to attribute the q win** — `include_log_upstream_area` on/off with
   the auto scaling held on — since this run bundles the two.
4. **Process lesson:** a falling RMSE/NSE at small-truth nodes can be a degenerate
   constant. Always check std(pred)/std(truth) per node AND look at the timeseries
   before calling a variable "fixed". (Same class of error as the E9 teacher-forcing
   trap.) Keep using 5-seed mean±std; keep ignoring single-seed `fixed_val_rmse`.

## E10 — per-node peak-weight (`peak_lambda`) sweep — `sava_small_v081_e10_peakweight_sweep`

**NAME:** box search, 4 cells, one knob
`train.strategy.peak_lambda ∈ {0.0, 1.0, 2.0, 4.0}` (`peak_gamma = 1`,
`peak_w_max = 4` held), on the pure-pushforward base (`rollout_grad = pushforward`,
`tf_weight = 0`, `lr = 1.3457e-4`, `mb_theta = 1.0`, full `[1,2,5,8,10]` curriculum,
8×64 / mlp 2, 250 epochs, always-on q≥0 floor). **⚠ Uses `loss_type = "huber"` with
`peak_delta = 1000`** — numerically identical to MSE across the O(1) normalized
range, but needed because the per-node peak stats (`uᵢ`/`sᵢ`) are only computed
under the `== :huber` gate ([src/run.jl](../src/run.jl) ~L674); `hps1` (λ=0) is
therefore an MSE-equivalent pure-pushforward control. Per-node weight
`w_i = min(1 + λ·peak_scoreᵢ, w_max)`, `peak_scoreᵢ = max(0, (target − uᵢ)/sᵢ)`.
Config:
[experiments/sava_small_v081_e10_peakweight_sweep/config.toml](../experiments/sava_small_v081_e10_peakweight_sweep/config.toml).

**SUMMARY — peak-weighting is a CLOSED lever; this test is stronger than E5 because
the weight actually bit and still gave no reliable benefit (mild net harm in
rollout).** Unlike E5 (inert, `w_mean ≈ 1.0005`), at λ=2 the weight genuinely
activated (`w_mean` 1.37, `c_peak` 0.996). Yet across the sweep: `amp` is **dead
flat** (7.02–7.32, rollout-neutral as hoped), pooled KGE is **flat within seed
noise** (0.82–0.85), and 1-step / `river_h` are **untouched** (`val_q_1step`
0.18–0.20; spatial `river_h` NSE −118 → −154, no help). Re-scored on the **deployed
free-rollout** timeseries (the E9 lesson), every weighted cell is **worse** in
`river_q` RMSE at the two largest nodes (outlet +24–37%, node74 +60–80%) because
the weight drives **over-shoot** (node74 peak ratio 0.87 → 1.16–1.41). The only
consistent positive is a mild pooled-FHV improvement (0.111 → 0.088/0.101/0.098),
offset by the RMSE degradation. The weight-activation is also **non-monotonic**
(λ=2 bites harder than λ=4 — `w_mean` 1.00017 / 1.37 / 1.05), i.e. seed/trajectory-
driven, not a clean dose. **Conclusion: close the peak-weight lever; the persistent
failures (`river_h`, outlet-dominated rollout error) need the distribution/scaling
work, not loss re-weighting.**

**The four cells (best-epoch; outlet = node1_r1, true peak 122.4):**

| cell | λ | `w_mean` / `c_peak` | **final_amp** | pooled KGE | pooled peak_ratio | pooled FHV | pbias | val_q_1step | river_h NSE | final fixed RMSE | frac_gt2 | best_ep | train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hps1 (ctrl) | 0.0 | 1.000 / 0.00 | 7.22 | 0.836 | 0.963 | 0.111 | 8.5 | 0.183 | −118 | 1559 | 1.0 | 26 | 2.22 h |
| hps2 | 1.0 | 1.00017 / 0.02 | 7.20 | **0.852** | 1.197 | **0.088** | 7.1 | **0.140** | −122 | 1.99e5 | 1.0 | 11 | 2.25 h |
| hps3 | 2.0 | **1.367 / 0.996** | 7.32 | 0.843 | **1.000** | 0.101 | 8.8 | 0.191 | −153 | **8.87** | **0.656** | 28 | 2.28 h |
| hps4 | 4.0 | 1.050 / 0.651 | 7.02 | 0.824 | 0.983 | 0.098 | 7.7 | 0.202 | −128 | 25.3 | 1.0 | 20 | 2.27 h |

**Deployed free-rollout `river_q` RMSE per gauge (control λ=0 → λ=4):**

| gauge | λ=0 | λ=1 | λ=2 | λ=4 |
|---|---|---|---|---|
| outlet (node1) | **12.28** | 16.84 | 15.20 | 16.38 |
| node74 | **0.504** | 0.901 | 0.812 | 0.834 |
| node152 | **0.183** | 0.210 | 0.226 | 0.210 |
| node183 | 0.112 | 0.106 | 0.106 | 0.119 |
| node48 | 0.100 | 0.101 | 0.100 | 0.095 |

**IMPROVEMENTS.**
- **Pooled FHV mildly better with weighting (weak evidence).** 0.111 → 0.088 / 0.101
  / 0.098 — the up-weighting does nudge high-flow volume error down. But it is offset
  by the rollout-RMSE degradation below and does not survive as a net win.
- **The weight genuinely bit at λ=2 (evidence — closes E5's open question).**
  `w_mean` 1.37, `c_peak` 0.996, `w_max` 4.0 — so the null result is NOT because the
  lever was dormant (E5's caveat); it is a real "weighting does not help" result.

**DEGRADED / FAILURE MODES.**
- **Deployed rollout is WORSE with any weighting (evidence — the decisive read).**
  `river_q` RMSE rises at the two largest nodes: outlet 12.28 → 15.2–16.8 (+24–37%),
  node74 0.504 → 0.81–0.90 (+60–80%). Cause = peak-driven **over-shoot** (node74
  peak ratio 0.87 → 1.16 / 1.34 / 1.41; node48 0.91 → 1.10–1.15). The pooled
  `peak_ratio` moving toward 1.0 (0.963 → 1.000 at λ=2) is over-shoot at some nodes
  cancelling under-shoot at others, **not** a genuine accuracy gain.
- **1-step and `river_h` untouched / worse (evidence).** `val_q_1step` 0.18–0.20 (no
  trend), spatial `river_h` NSE −118 → −122 → −153 → −128 (worse at λ=2). Peak
  weighting does not address the binding `river_h`/1-step constraint.
- **Weight activation is non-monotonic / seed-driven (evidence).** `w_mean` 1.00017
  (λ=1) → 1.37 (λ=2) → 1.05 (λ=4): higher λ bit *less*. Activation depends on the
  training trajectory, so even the "dose" is not clean — reinforcing that the effect
  is dominated by seed/trajectory noise.
- **Fixed-horizon is hopelessly seed-dominated (evidence — process note).** hps1
  (λ=0) is a 4th pure-pushforward replicate; final fixed RMSE now spans
  **{9.3, 30.7, 95, 1559}** across identical-intent configs. hps3's low frac_gt2
  (0.656) and RMSE 8.87 are NOT attributable to λ. Ignore single-cell fixed-horizon.

**HYPOTHESES.**
- *(evidence)* Peak-weighting is **orthogonal to the rollout operator** (amp flat,
  KGE flat) but **not free** in free rollout: forcing sharper peaks in the training
  objective biases the model toward over-shoot, which spatial accumulation amplifies
  at the large nodes → higher rollout RMSE. So the lever can only trade peak-bias for
  volume-error, it cannot add skill.
- *(speculation)* The `river_h` failure (NSE ~−120 everywhere, invariant to loss/
  weighting/curriculum across E5–E10) is a **scaling/normalisation** problem, not a
  loss-shape problem — consistent with it being the one axis untouched by every loss
  lever tried. Prioritise TODO §1.

**RECOMMENDATIONS.**
1. **Close the peak-weight lever.** Keep `peak_lambda = 0` (plain MSE) on the
   pushforward base; do not sweep λ/γ/w_max further. E5 (inert) + E10 (bit but no
   benefit) together close it.
2. **Redirect to distribution/scaling (TODO §1).** `river_h` and outlet-dominated
   rollout error are the binding failures and are invariant to every loss lever
   tried (E4→E10) — they are the next real target.
3. **Apply the engineering fix** (gate `peak_stats` on `loss_type == :huber ||
   peak_lambda > 0`) only if peak-weighting is ever revisited, to drop the
   `peak_delta = 1000` workaround.
4. **Never trust single-cell fixed-horizon RMSE** (now replicated 4× at 9.3–1559);
   judge on deployed free-rollout per-node RMSE/peak and multi-seed replicates.

## E9 — hybrid-loss (`pushforward_tf_weight`) sweep — `sava_small_v081_e9_hybrid_sweep`

**NAME:** `sava_small_v081_e9_hybrid_sweep` (box search, 4 cells, one knob:
`train.strategy.pushforward_tf_weight ∈ {0.0, 0.25, 0.5, 0.75}` = `(1−α)`;
everything else at the E6-pushforward base — `rollout_grad = pushforward`, MSE,
`lr_start = 1.3457e-4`, `mb_theta = 1.0`, full `[1,2,5,8,10]` curriculum, 8×64 /
mlp 2, 250 epochs, always-on q≥0 floor). **The keystone experiment** — designed to
break the E6 trade-off (pushforward stabilises the rollout but wrecks the 1-step /
`river_h` fit) by adding a teacher-forced 1-step term to the endpoint-only loss:
`L = α·L_pushforward(endpoint) + (1−α)·L_1step(ground-truth)`. Config:
[experiments/sava_small_v081_e9_hybrid_sweep/config.toml](../experiments/sava_small_v081_e9_hybrid_sweep/config.toml).

**SUMMARY — the hybrid loss fixes the *teacher-forced* 1-step metric, but that gain
does NOT carry to the free rollout, so tf is not worth it on this evidence.** The
`val_*_1step` metrics recover dramatically (`val_q_1step` 0.152→0.017 at tf=0.25,
≈ full_bptt; `val_h_1step` 9.34→1.55) — but these are **one-step, ground-truth-fed**
errors, not deployed skill. Re-scoring the **free-rollout** validation timeseries
(what actually gets plotted) shows the tf=0.25 benefit nearly evaporates and is
**outlet-localised**: outlet `river_q` RMSE 13.30→12.27 (−8%, plausibly within the
seed band), MAE −27%, peak ratio 0.71→0.86 are the only clear wins; upstream gauges
are a wash-or-worse (node152 q_RMSE +39%), and rollout `river_h` is **mixed to
worse** (outlet RMSE 3.91→6.40, +64%). So the E6 1-step/`river_h` regression is
**not** meaningfully fixed *in rollout*, and the **3.3× wall-clock cost** buys
little. What IS seed-robust: the low-amp pushforward solution is lost with any tf
(`amp` 7.7→13.5), `tf ≥ 0.5` is catastrophic (over-prediction → fixed RMSE 1e6→1e31),
and `amp` decouples from rollout stability. **Revised verdict: keep pure pushforward
as the base;** tf=0.25 needs a multi-seed run proving the outlet peak/MAE gain is
real before adoption. (Seed context: pure pushforward replicated 3× gives fixed RMSE
{95, 9.3, 30.7} — the horizon metric is seed-dominated.)

**The four cells (best-epoch; outlet = node1_r1 daterange, true max 122.4):**

| cell | tf_weight | **final_amp** | best_val_rmse | final fixed RMSE | frac_gt2 | pooled KGE | outlet ratio | pbias | q_nse med / p10 | **val_q_1step** | **val_h_1step** | river_h NSE | best_ep | train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hps1 | 0.0 | **7.70** | 5.90 | 30.7 | 1.0 | **0.875** | 0.71 | 6.8 | 0.977 / **0.839** | 0.152 | 9.34 | −124 | 30 | 2.23 h |
| **hps2** | **0.25** | 13.54 | 5.95 | **12.4** | **0.906** | 0.853 | 0.86 | 8.6 | 0.976 / 0.837 | **0.017** | 1.55 | −86 | 14 | 7.36 h |
| hps3 | 0.5 | 13.41 | 5.80 | **1.19e6** | 1.0 | 0.735 | 1.03 | 15.5 | 0.971 / 0.809 | 0.014 | 0.92 | −63 | 16 | 7.39 h |
| hps4 | 0.75 | 12.02 | 5.78 | **2.9e31** | 1.0 | 0.687 | 1.26 | 20.4 | 0.977 / 0.776 | **0.012** | **0.69** | −41 | 19 | 7.29 h |
| *E6 full_bptt* | *1.0* | *11.03* | *120903* | *Inf* | *1.0* | *0.681* | *1.29* | *—* | *0.976 / 0.77* | *0.0144* | *—* | *−7.9* | *13* | *4.98 h* |

**Free-rollout validation timeseries — the deployed skill (hps1 tf=0 → hps2 tf=0.25),
RMSE per gauge on the daterange window.** This is the corrective read: the
`val_*_1step` columns above are teacher-forced and do NOT represent this.

| gauge | q RMSE tf=0 | q RMSE tf=0.25 | Δq | h RMSE tf=0 | h RMSE tf=0.25 | Δh |
|---|---|---|---|---|---|---|
| outlet (node1) | 13.30 | 12.27 | **−8%** | 3.91 | 6.40 | **+64%** |
| node74 | 0.569 | 0.538 | −5% | 1.29 | 0.74 | −43% |
| node152 | 0.175 | 0.244 | **+39%** | 1.88 | 1.95 | +4% |
| node183 | 0.117 | 0.111 | −5% | 0.76 | 0.70 | −8% |
| node48 | 0.105 | 0.109 | +4% | 15.70 | 14.33 | −9% |

(Outlet q MAE 10.12→7.38 −27% and peak ratio 0.71→0.86 are the only clear tf=0.25
wins; everything else is a wash or mixed. Single seed.)

**IMPROVEMENTS.**
- **Teacher-forced 1-step metric recovers strongly (evidence — but see the caveat).**
  `val_q_1step` 0.152 → 0.017 → 0.014 → 0.012 (matches full_bptt 0.0144 at tf=0.25);
  `val_h_1step` 9.34 → 1.55 → 0.92 → 0.69; spatial `river_h` NSE −124 → −41. **CAVEAT:
  these are one-step, ground-truth-fed errors and do NOT translate to free rollout**
  (see the rollout table) — so E6 caveat #2 is *not* meaningfully fixed where it
  matters. Treat this as a diagnostic of the 1-step map, not a skill gain.
- **Modest outlet-only `river_q` rollout gain at tf=0.25 (weak evidence, single
  seed).** Outlet RMSE −8% (likely within seed band), MAE −27%, peak ratio 0.71→0.86.
  Confined to the outlet; upstream gauges wash-or-worse, rollout `river_h` mixed to
  worse (outlet +64%). Not worth the 3.3× cost without multi-seed proof.

**DEGRADED / FAILURE MODES.**
- **Low-amp pushforward solution lost with any tf > 0 (evidence).** `amp`
  7.70 → 13.5 / 13.4 / 12.0 — jumps to ≥ full_bptt's 11 and stays. Low-amp and
  sharp-1-step are **opposed**; this knob trades along that axis, it does not escape
  it. The literal win condition (`amp ≈ 6.4`) is **not met**.
- **`tf ≥ 0.5` catastrophic (evidence).** Over-prediction (outlet 0.71 → 1.03 → 1.26,
  pbias 6.8 → 20.4, pooled peak_ratio 0.91 → 1.16) compounds in free rollout → fixed
  RMSE 1.19e6 (tf=0.5), **2.9e31** (tf=0.75). Benign KGE decays 0.875 → 0.687,
  q_nse p10 0.839 → 0.776.
- **`amp` decouples from rollout stability under hybrid training (evidence —
  undercuts E6 mechanism).** hps2 has the **highest** amp (13.5) yet the **best**
  (bounded) rollout; hps3/hps4 have similar amp but diverge. So amp no longer orders
  fixed-horizon outcomes — the tf-driven **over-prediction bias**, not amp, is the
  operative failure mode at high tf. E6's "amp is the mechanism" needs multi-seed
  re-examination.
- **`river_h` improved but NOT solved (evidence).** Best NSE −41 (tf=0.75) is still
  badly negative; the hybrid loss lifts it but does not make it skilful.
- **`tf > 0` is ~3.3× slower for little rollout gain (evidence).** 26.5 ks vs 8.0 ks
  (extra teacher-forced 1-step forward/backward per step). Combined with the
  near-flat free-rollout timeseries, the cost/benefit is poor. `best_epoch` is early
  everywhere (14–30) and `best_val_rmse` is flat (~5.8–5.95) — the selection metric
  does not discriminate.
- **The `val_*_1step` metric is misleading for this loss (evidence — process
  lesson).** It improved 9× yet the deployed free-rollout timeseries barely moved
  (and worsened on outlet h). Judging the hybrid loss on `val_*_1step` overstated
  its value; always score it on **free-rollout** timeseries.

**HYPOTHESES.**
- *(evidence)* The system has a **fundamental low-amp ↔ sharp-1-step tension**: the
  contractive/smoothed map pushforward learns (low amp, stable rollout) is the same
  one that fits the sharp 1-step transition poorly, and vice versa. Loss weighting
  moves along this axis but cannot escape it — a faithful rollout AND a sharp 1-step
  map may be **unreachable via loss weighting alone**.
- *(speculation)* The amp/rollout decoupling suggests the fixed-horizon divergence
  at high tf is a **bias** phenomenon (systematic over-prediction from matching
  sharp peaks) rather than a **gain** (amp) phenomenon — so the remaining lever may
  be an explicit anti-bias / volume constraint, not further gain reduction.

**RECOMMENDATIONS.**
1. **Keep pure pushforward (`tf_weight = 0`) as the working base.** On this
   single-seed evidence the free-rollout timeseries barely improves at tf=0.25 (and
   worsens on outlet h) for 3.3× the wall-clock — not a justified base change. **Do
   NOT exceed 0.25** regardless (over-prediction blow-up at tf≥0.5).
2. **Do not adopt tf=0.25 without a multi-seed {0, 0.25} run (≥3 seeds each)**
   proving the outlet `river_q` peak/MAE gain is real and not seed noise (the 8%
   outlet RMSE gap is plausibly within the pure-pushforward seed band). Same run
   settles the amp/rollout decoupling.
3. **Score any future hybrid-loss variant on free-rollout timeseries, never on
   `val_*_1step`** — E9 showed a 9× teacher-forced-metric gain that did not survive
   rollout.
4. **Treat `river_h` as unsolved** (rollout outlet h got *worse* at tf=0.25); it
   likely needs the separate scaling/normalisation work (TODO §1), not tf.
5. **Re-examine the E6 "amp is the mechanism" claim** in light of the decoupling;
   the operative high-tf failure is over-prediction bias, not gain.

## E8 — curriculum-schedule (rollout-depth) sweep — `sava_small_v081_e8_schedule_sweep`

**NAME:** `sava_small_v081_e8_schedule_sweep` (box search, 3 cells; whole
`[train.strategy]` table replaced per cell so steps + durations stay consistent,
each dict summing to 250 epochs, `pushforward` + MSE + `tf_weight = 0` pinned).
Deepest curriculum horizon **10 → 20 → 30** (`nhz` 11 / 21 / 31); everything else
at the E6-pushforward base (`lr_start = 1.3457e-4`, `mb_theta = 1.0`, 8×64 /
mlp 2, 250 epochs, always-on q≥0 floor). Config:
[experiments/sava_small_v081_e8_schedule_sweep/config.toml](../experiments/sava_small_v081_e8_schedule_sweep/config.toml).

**SUMMARY — the hypothesis is refuted, but the design confounds depth with epoch
budget; a clean schedule study is still owed.** The premise was that training to
`eval_horizon = 30` would close the 3× train/eval-horizon extrapolation and cut
the horizon-30 over-shoot. Instead, going deeper made the **fixed-horizon rollout
worse** (`frac_gt2` 0.75 → 0.875 → 1.0; final RMSE 9.3 → 15.7 → **3.6e6**), and the
horizon-30 cell — trained exactly to the eval horizon — still diverges at
horizon 30. **But the sweep varies three things at once** (max horizon,
phase-count, and — under the fixed 250-epoch budget — epochs-per-phase): going
hps1→hps3 **halved** the `steps=1` teacher-forced budget (50 → 25 epochs). So the
two failure modes have *different* causes: the **gradient explosions** at depth 30
(137 non-finite skips, 66 back-offs, max grad 1.2e16; diverging final models,
val_rollout 416 @20 / 3.9e13 @30) are genuinely **depth-driven** (longer detached
prefix ⇒ endpoint further off-trajectory ⇒ larger gradient), whereas the **1-step
/ `river_h` starvation** (val_h_1step 8.6 → 122 → 161) is largely a **shallow-
budget** effect (less time at `steps=1`, and training ends far from it).
**Critically, all three best checkpoints sit in the `steps=1` phase** (epochs
18/10/22), so the deep training never once beat the shallow checkpoint
(`best_val_rmse` flat 5.68→6.10→6.01) and the apparent best-epoch skill gain is
**not** a depth benefit. Net: **as-designed deepening is a net negative on pure
pushforward, but this cannot isolate depth from budget — a proper schedule study
(shallow budget held fixed) is still needed. Run E9 first.**

**The three cells (best-epoch; outlet = node1_r1 daterange, true max 122.4):**

| cell | deepest | **final_amp** | best_val_rmse | final fixed RMSE | **frac_gt2** | final peak_ratio | pooled KGE | pbias | fhv | outlet ratio | q_nse med / p10 | val_q_1step | val_h_1step | best_ep | skips | backoffs | train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hps1 | 10 | 7.40 | **5.68** | **9.3** | 0.75 | 2.92 | 0.885 | 6.4 | 0.072 | 0.81 | 0.979 / 0.843 | **0.144** | **8.59** | 18 | 0 | 0 | 2.27 h |
| hps2 | 20 | **8.97** | 6.10 | 15.7 | 0.875 | 20.98 | 0.938 | 3.0 | 0.036 | 0.80 | 0.979 / **0.866** | 0.156 | 122.5 | 10 | 0 | 0 | 3.06 h |
| hps3 | 30 | 6.73 | 6.01 | **3.6e6** | 1.0 | 5.8e6 | **0.948** | **2.6** | **0.028** | 0.76 | 0.979 / 0.856 | 0.292 | 161.3 | 22 | **137** | **66** | 3.82 h |
| *E6 pushforward* | *10* | *6.37* | *1196* | *61,092* | *1.0* | *1.67e5* | *0.876* | *—* | *—* | *0.93* | *0.980 / 0.85* | *0.165* | *—* | *200* | *0* | *0* | *2.03 h* |

**IMPROVEMENTS.**
- **Best-epoch benign skill trends up across cells — but NOT attributable to depth
  (evidence + confound).** pooled KGE 0.885 → 0.938 → 0.948, pbias 6.4 → 3.0 → 2.6,
  fhv 0.072 → 0.036 → 0.028. The monotone *direction* is real, but **all three
  best checkpoints are in the `steps=1` phase** (best_epoch 18/10/22), so none saw
  deep rollout training — this cannot be a depth benefit. It reflects shallow-phase
  training + differing `steps=1` epoch counts + seed variance. Do **not** read it
  as "deeper ⇒ better skill."
- **q_nse p10 mildly up** (0.843 → 0.866 → 0.856) — marginal, within seed band.

**DEGRADED / FAILURE MODES.**
- **Fixed-horizon over-shoot got WORSE, not better (evidence — hypothesis
  refuted).** `frac_gt2` 0.75 → 0.875 → **1.0**; final RMSE 9.3 → 15.7 → **3.6e6**.
  Training to the eval horizon did **not** close the gap; the horizon-30 cell
  diverges at horizon 30.
- **Depth destabilises pushforward training (evidence — depth-driven).** hps3:
  **137 non-finite skips, 66 back-offs, max grad 1.2e16**; final models diverge
  (val_rollout 416 @20, 3.9e13 @30); `best_epoch` collapses (18 → 10). The
  unanchored deep-endpoint loss explodes — this one IS intrinsic to horizon length.
- **1-step / `river_h` starved harder (evidence — mostly budget-driven).**
  val_h_1step 8.6 → 122 → 161; val_q_1step 0.144 → 0.292. The `steps=1` budget
  shrank 50 → 25 and all best checkpoints are shallow, so this is largely the
  epoch-redistribution confound, not pure depth — the cost E9 (per-phase 1-step
  term) is designed to offset regardless of budget.
- **`amp` non-monotonic (evidence).** 7.40 → 8.97 → 6.73 — no clean depth effect;
  the mid cell is *worse* than the control.
- **1.35–1.68× slower** (2.27 → 3.06 → 3.82 h) with no usable payoff.

**HYPOTHESES.**
- *(evidence)* The two failures have **different causes** (the design confounds
  them): gradient explosions are **depth-driven** (longer detached prefix ⇒ larger
  endpoint residual/gradient — intrinsic to horizon length, budget-independent),
  while 1-step/`river_h` decay is **budget-driven** (the `steps=1` phase shrank
  50 → 25 and training ends far from it — would occur even if the added phases were
  shallow). The sweep cannot separate these on its own.
- *(evidence)* Depth delivered **no realised benefit**: best checkpoints are all
  shallow, `best_val_rmse` is flat, and the final deep models diverge. Whatever
  useful signal deep supervision carries was never converted into a selected model.
- *(speculation)* With `pushforward_tf_weight > 0` (E9) re-injecting the 1-step
  term at *every* phase, the shallow map is protected regardless of budget,
  neutralising the budget failure and letting depth be tested on its own merits —
  the **E8×E9 stack**. Separately, a **budget-controlled schedule study** (below)
  is needed to isolate depth from fragmentation.

**RECOMMENDATIONS.**
1. **Do NOT deepen the curriculum on pure pushforward** (`tf_weight = 0`). It is a
   net negative: worse fixed-horizon rollout, unstable training, starved h/1-step,
   slower.
2. **Run E9 first, then revisit depth as an E8×E9 stack** — deepen only with a
   non-zero `pushforward_tf_weight` (and consider tighter `grad_clip` / more
   `phase_backoff` for the horizon-30 phase).
3. **Keep the deepest phase at ~10 for now** (hps1 is the best fixed-horizon cell
   and the only clean-training one).
4. **A clean schedule study is STILL OWED — this sweep confounds depth with epoch
   budget.** Design the follow-up with proper controls: (a) **isolate
   fragmentation** — max horizon 10 but chopped into ~9 short phases (hps3's
   phase-count without the depth); (b) **isolate depth** — add deep phases while
   **holding ~50 epochs at `steps=1`** (steal from mid phases or raise total
   epochs); (c) consider a **longer total budget** so deep phases get real epochs
   *and* the shallow map is preserved. Only then can "is deeper better?" be
   answered. Until then, treat E8's depth verdict as *as-designed*, not intrinsic.
5. **Report `frac_gt2` with a seed caveat** — this control gave 0.75 vs E7's
   identical-config 1.0; the metric is seed-chaotic (do not rank cells by it).

## E7 — training-noise (input-perturbation) sweep — `sava_small_v081_e7_noise_sweep`

**NAME:** `sava_small_v081_e7_noise_sweep` (box search, 5 cells, one knob:
`train.strategy.noise_scale ∈ {0.0, 0.01, 0.03, 0.1, 0.3}`, normalized/z-scored
state units; everything else at the **E6-pushforward** base — `rollout_grad =
pushforward`, MSE, `lr_start = 1.3457e-4`, `mb_theta = 1.0`, full `[1,2,5,8,10]`
curriculum, 8×64 / mlp 2, 250 epochs). `hps1` (noise=0) is the E6-pushforward
control — but note the code now carries the always-on q≥0 floor
(`_floor_q_norm_nonnegative`, src/gnn.jl) added *after* E6, so `hps1` doubles as a
(seed-confounded) A/B of that floor vs E6. Config:
[experiments/sava_small_v081_e7_noise_sweep/config.toml](../experiments/sava_small_v081_e7_noise_sweep/config.toml).

**SUMMARY — noise is a weak/chaotic lever; the q≥0 floor is the boundedness win.**
Two findings. **(1)** The hypothesis that *noise lowers `amp`* is **rejected**:
`amp` sits at 6.8–7.5 in every cell with no trend vs noise. **(2)** Every E7 cell
is far more bounded than E6, including the noise=0 control — `hps1` improved
`best_val_rmse` **1196 → 5.60** and final fixed RMSE **61,092 → 95** vs the E6
pushforward cell, whose only code delta is the always-on q≥0 floor. That ~200–600×
jump exceeds E5's ~80× chaotic band, so the **floor** is the credible driver (not
seed). Noise *did* move `frac_gt2` off 1.0 — but only at 0.01 (0.844) and 0.1
(0.875); 0.03 **diverged** (final RMSE 1.07e13) and 0.3 held at 1.0. The
non-monotone zig-zag = a weak signal swamped by seed chaos, not a dose-response.
Noise mildly improves benign skill with dose (pooled KGE 0.782→0.908, pbias
11.7→4.7) and the 1-step/`river_h` fit peaks at 0.1, but `river_h` NSE stays
catastrophic (~−93) — **noise does not fix the pushforward h/1-step regression.**
No cell diverges on the benign daterange (outlet ratio 0.68–1.0). Best balance:
**hps4 (noise=0.1)**.

**The five cells (best-epoch; outlet = node1_r1 daterange, true max 122.4):**

| cell | noise | **final_amp** | best_val_rmse | final fixed RMSE | **frac_gt2** | final peak_ratio | pooled KGE | pooled peak_ratio | pbias | outlet ratio | q_nse med / p10 | val_q_1step | val_h_1step | best_epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hps1 | 0.0 | 7.09 | **5.60** | 95 (finite) | 1.0 | 69.8 | 0.782 | 1.045 | 11.7 | 0.97 | 0.978 / 0.812 | 0.150 | 8.05 | 26 |
| hps2 | 0.01 | 7.52 | 7.28 | **11.4** | **0.844** | 3.91 | 0.880 | 0.897 | 6.3 | 0.68 | 0.981 / 0.856 | 0.164 | 9.53 | 18 |
| hps3 | 0.03 | 7.10 | 6.26 | **1.07e13** *(diverges)* | 1.0 | 3.34e13 | 0.849 | 1.006 | 7.8 | 1.00 | 0.981 / 0.854 | 0.149 | 8.32 | 150 |
| **hps4** | **0.1** | 7.15 | 6.38 | **15.9** | **0.875** | 5.74 | 0.872 | 0.966 | 6.1 | 0.81 | 0.982 / 0.859 | **0.109** | **6.24** | 22 |
| hps5 | 0.3 | **6.76** | 6.32 | 19.3 | 1.0 | 18.6 | **0.908** | 0.924 | **4.7** | 0.81 | 0.983 / **0.877** | 0.136 | 6.91 | 44 |
| *E6 pushforward* | *0* | *6.37* | *1196* | *61,092* | *1.0* | *1.67e5* | *0.876* | *1.086* | *—* | *0.93* | *0.980 / 0.85* | *0.165* | *—* | *200* |

**IMPROVEMENTS.**
- **q≥0 floor → step-change in boundedness (evidence, seed-confounded).** hps1
  vs E6-pushforward (identical config, only the added always-on floor differs):
  `best_val_rmse` 1196→5.60, final fixed RMSE 61,092→95. Magnitude ~200–600× is
  beyond the E5 chaotic band (~80×), so credited to the floor. Carry it forward.
- **Mild noise nudges `frac_gt2` below 1.0 (weak evidence).** 0.01→0.844 and
  0.1→0.875 are the first sub-1.0 `frac_gt2` values in the series — but see the
  non-monotonicity caveat; treat as fragile until multi-seed confirmed.
- **Benign skill improves with noise dose (evidence).** pooled KGE 0.782→0.908,
  pbias 11.7→4.7, q_nse p10 0.812→0.877 monotone in noise. Cheap regularisation.
- **1-step/h best at noise=0.1 (evidence, partial).** `val_q_1step` 0.109 and
  `val_h_1step` 6.24 are the sweep-best — mild help, not a cure.

**DEGRADED / FAILURE MODES.**
- **`amp` does NOT respond to noise (evidence — hypothesis rejected).** Flat
  6.8–7.5, no trend. The `frac_gt2` gains are NOT via reduced per-step gain, so
  the "noise → contractive fixed point" story is unsupported here.
- **Non-monotone / chaotic dose-response (evidence).** 0.03 diverged (final RMSE
  1.07e13) between two stable neighbours (0.01, 0.1); 0.3 held `frac_gt2`=1.0.
  Single-seed noise cannot be trusted as a clean lever — the signal is weak
  relative to seed chaos (per E5).
- **`river_h` regression persists (evidence).** river_h NSE ~−82…−109 in every
  cell; noise does not fix the endpoint-only-supervision cost. → E9's job.

**HYPOTHESES.**
- *(evidence)* The q≥0 floor removes a negative-discharge feedback path that let
  the free rollout blow up; it bounds the tail far more than any noise level. The
  cleanest confirmation is a **fixed-seed A/B toggling the floor** (code toggle,
  since it is now always-on).
- *(speculation)* Noise's real value is mild off-trajectory regularisation
  (benign KGE/pbias, slight 1-step/h help), not stability. Its `frac_gt2` effect
  may be a seed artefact; a 3-seed repeat at {0, 0.05, 0.1} would settle it.

**RECOMMENDATIONS.**
1. **Adopt the q≥0 floor as permanent** (already always-on) and treat it as the
   headline boundedness lever, not noise.
2. **The cell RANKING is within seed noise — do NOT read "0.1 is best" as a tuned
   value.** The whole-sweep pooled-KGE spread is 0.782→0.908 = **0.13**, at/below
   the single-config reseed band (~0.15, E1 vs E2-hps1). Only the **monotone
   direction** survives that noise floor: benign skill improves smoothly with dose
   (q_nse p10 0.812→0.877, pbias 11.7→4.7, KGE ↑ across all 5 points — a 5-point
   monotone trend is far harder to get by chance than a single "winner"). The
   per-cell winners on the **chaotic** axes (`frac_gt2` zig-zag 1.0/0.844/1.0/
   0.875/1.0; 0.03 diverging to RMSE 1e13 between two stable neighbours;
   `val_q_1step` un-ordered) are **coincidence**, not a ranking. `frac_gt2` is also
   coarse (32 anchors → ~0.03 granularity), so its sub-1.0 dips are not reliable.
3. **If used, carry noise for the REGULARISATION direction, not a tuned value:**
   pick a **small** ~0.05 for the smooth benign-skill benefit — NOT because 0.1 won
   a horse race — and only keep it if a **≥3-seed repeat at {0, 0.05, 0.1}**
   confirms the effect clears seed noise. Given `amp` did not move and the effect
   is within the reseed band, noise is a **low-priority** knob.
4. **Do not raise noise ≥0.3** (no benefit; `frac_gt2` back to 1.0).
5. **Priority stays E9 (hybrid loss)** — the persistent `river_h`/1-step
   regression is untouched by noise and is the next real target.

## E6 — rollout-gradient strategy comparison — `sava_small_v081_e6_rollout_grad`

**NAME:** `sava_small_v081_e6_rollout_grad` (box search, 3 cells, one knob:
`train.rollout_grad ∈ {full_bptt, detached, pushforward}`; everything else held
at the stable E1 **MSE** baseline — `lr_start = 1.3457e-4`, `mb_theta = 1.0`,
`noise_scale = 0`, full `[1,2,5,8,10]` curriculum, 8×64 / mlp 2, 75,009 params,
250 epochs). First head-to-head of the training-time error-correction lever that
E4/E5 identified as the real priority (loss/θ are NOT stability levers). Config:
[experiments/sava_small_v081_e6_rollout_grad/config.toml](../experiments/sava_small_v081_e6_rollout_grad/config.toml).

**SUMMARY — the first lever that moves the mechanism.** `pushforward` is the
**first intervention in the entire E-series to lower `amp`** (11.03 → **6.37**,
−42%) — a quantity that was invariant to loss (E5), δ (E5), and, by design, θ=1.
It is also the **only** cell with a **finite** final fixed-horizon RMSE (61,092 vs
full_bptt 9.4e18, detached 1.26e21) and the best fixed-horizon selection score
(`best_val_rmse` **1,196** — ~100× better than full_bptt's 120,903, ~1000× better
than detached's 1.18e6). On the benign daterange rollout it is the best by every
pooled and per-node measure (pooled KGE **0.876**, peak_ratio **1.086**, per-node
`river_q` NSE median **0.980** / p10 **0.85** / mean **0.95**, outlet 0.93×), and
it trains **2.4× faster** (2.03 h vs 4.98 h) thanks to O(1) tape depth. **This
confirms the E4/E5→E6 thesis: the rollout instability is autoregressive exposure
bias, attackable via the rollout gradient / state exposure — NOT via the
objective.** Caveats: (1) it only **damps** the stiff-anchor divergence (~13
orders: final peak_ratio 1.7e5 vs 9.4e18), it does **not cure** it —
`frac_gt2 = 1.0` still holds for all three modes; (2) it badly **regresses the
teacher-forced 1-step fit and `river_h`** (classic pushforward trade-off, below).
`detached` is a **net negative**; `full_bptt` validates as the E1 control.

**The three modes (best-epoch, daterange outlet = node1_r1, true max 122.4):**

| mode | q_1step | outlet ratio | pooled KGE | pooled peak_ratio | per-node NSE med / p10 / mean | **final_amp** | best_val_rmse | final fixed RMSE | final peak_ratio | train |
|---|---|---|---|---|---|---|---|---|---|---|
| full_bptt *(=E1 control)* | 0.0144 | 1.29× | 0.681 | 1.43 | 0.976 / 0.77 / 0.91 | 11.03 | 120,903 | **Inf** (9.4e18) | 9.4e18 | 4.98 h |
| detached | 0.0182 | 1.32× | −0.054 | 2.84 | 0.968 / 0.64 / 0.60 | **12.71** | 1.18e6 | **Inf** (1.26e21) | 1.26e21 | 4.67 h |
| **pushforward** | **0.165** | 0.93× | **0.876** | **1.086** | **0.980 / 0.85 / 0.95** | **6.37** | **1,196** | **61,092** | **1.67e5** | **2.03 h** |
| *E1 (MSE ref)* | *0.0144* | *1.9×* | *0.577* | *2.29* | *0.973 / 0.772 / 0.884* | *11.5* | *—* | *Inf (1e23)* | *—* | *—* |

**IMPROVEMENTS.**
- **Rollout gradient IS a lever on `amp` (evidence — the key result).**
  Pushforward `final_amp` 6.37 vs full_bptt 11.03 and the E1–E5 invariant ~11–12.
  `mb_gain` is still pinned at 21.946 (that term is geometry, not learnable), but
  the learnable q→h amplification finally responds — to *state exposure*, exactly
  where E5 predicted the mechanism lives.
- **Pushforward: first finite fixed-horizon rollout (evidence).** Final
  `val_rmse` 61,092 (finite) and final peak_ratio 1.7e5 vs full_bptt's Inf /
  9.4e18 — the stiff anchors are damped ~13 orders of magnitude. `best_val_rmse`
  1,196 makes it the first model whose selection metric is O(10³), not O(10⁵–10⁶).
- **Best benign-rollout skill and cheapest (evidence).** Pooled KGE 0.876 /
  peak_ratio 1.086, per-node NSE p10 0.85 (all best), and 2.4× faster wall-clock
  (no gradient checkpointing — `use_ckpt` is full_bptt-only). A rare
  accuracy-and-speed win.
- **Control validates the harness (evidence).** full_bptt reproduces E1: `amp`
  11.03 ≈ 11.5, `val_q_1step` 0.0144 = 0.0144, pooled KGE 0.681 (E1 0.577),
  outlet 1.29× (E1 1.9×, within the chaotic band per E5). Harness unchanged.

**DEGRADED / FAILURE MODES.**
- **Pushforward wrecks the teacher-forced 1-step fit and `river_h` (the
  trade-off).** `val_q_1step` 0.165 (11× worse than full_bptt's 0.0144),
  `val_h_1step` 8.58 (10× worse), spatial `river_h` NSE median **−96.3** (vs
  full_bptt −7.9). It supervises only the endpoint after a detached k-1 roll, so
  in deep curriculum phases it never directly constrains the 1-step map — q-rollout
  robustness is bought at the cost of the 1-step operator and h everywhere.
  **Note the 1-step q metric is a *poor proxy*:** pushforward has the worst
  `val_q_1step` yet the *best* q rollout — select on rollout/spatial, not 1-step.
- **Still not truly stable.** `frac_gt2 = 1.0` for all three — every mode still has
  anchors that exceed 2× at some point. Pushforward damps but does not eliminate
  the stiff-anchor divergence.
- **`detached` is a net negative (evidence).** Worse 1-step (0.0182), worse pooled
  KGE (−0.054), worst spatial mean (0.60), and `amp` actually *rises* to 12.71 —
  the myopic truncation-length-1 gradient exposes the model to its own drifted
  state but gives no multi-step credit assignment, so it never learns to correct
  the compounding amplification. Barely faster than full_bptt. Drop it.
- **`river_h` remains broken in all modes** (spatial NSE −7.9 / −38.6 / −96.3);
  the q-side gains do not transfer to h, and pushforward makes h worse.

**HYPOTHESES.**
- **The instability is autoregressive exposure bias — CONFIRMED as attackable
  (evidence).** E5 closed the loss (amp δ-invariant); E6 opens the rollout gradient
  (amp mode-dependent, pushforward −42%). The lever that moves the mechanism is
  *what state the model is trained on*, not *how errors are penalised*. This is the
  central positive result of the E-series.
- **Endpoint-only supervision under-constrains the 1-step map and h (evidence +
  interpretation).** Pushforward's finite-rollout gain and its 1-step/h regression
  are two faces of the same mechanism (supervise the drifted endpoint, not the
  step). Suggests a **hybrid**: pushforward endpoint term + a teacher-forced 1-step
  term to recover the 1-step operator and h. Speculation until tested.
- **Damped-not-cured ⇒ pushforward is necessary but not sufficient (interpretation).**
  `frac_gt2` still 1.0 implies a residual instability that a single lever won't
  close; pair pushforward with noise injection and the q≥0 floor.

**RECOMMENDATIONS.**
1. **Adopt `pushforward` as the base rollout-gradient mode.** First lever to move
   `amp` and the first finite fixed-horizon rollout; best benign-rollout skill and
   2.4× cheaper. Make it the new baseline for the stability workstream.
2. **Fix the pushforward 1-step/`river_h` regression** — highest-priority follow-up.
   Try a **hybrid loss** (pushforward endpoint term + teacher-forced 1-step term),
   or restrict pushforward to the deeper curriculum phases only (keep steps=1–2
   teacher-forced). Goal: keep `amp`↓ and finite rollout while recovering
   `val_q_1step` and h.
3. **Drop `detached`** — a dead end (myopic gradient, `amp` rises, worse across the
   board).
4. **Stack the remaining levers on the pushforward base** now that it works:
   (a) rollout **noise injection** (`noise_scale > 0`), (b) **q ≥ 0** propagating-
   state floor, (c) the distribution/scaling conditioning fixes (TODO §1) for the
   downstream nodes. Natural next experiment: **pushforward × noise_scale**.
5. **Selection-metric caveat:** `val_q_1step` is a poor proxy under pushforward
   (worst 1-step, best rollout) — select and report on rollout/spatial/fixed-horizon
   metrics, not the teacher-forced 1-step.

## E5 — peak-Huber δ (knee) sweep — `sava_small_v081_e5_delta_sweep`

**NAME:** `sava_small_v081_e5_delta_sweep` (box search, 5 cells, one knob:
`train.strategy.peak_delta ∈ {0.25, 0.5, 1.0, 2.0, 5.0}`; everything else held at
the stable E1/E4 baseline — `loss_type = "huber"`, `peak_lambda = 2`,
`peak_w_max = 4`, hand-set `lr_start = 1.3457e-4`, `mb_theta = 1.0`,
`noise_scale = 0`, full `[1,2,5,8,10]` curriculum, 8×64 / mlp 2, 75,009 params,
250 epochs). Tests the **E4 δ-tail hypothesis**: with residuals in normalized
σ≈1 space, `δ = 0.5` puts the extreme-cell errors in Huber's *linear* regime,
giving a weaker restoring gradient than MSE's quadratic; raising δ should push
Huber back toward MSE. Config:
[experiments/sava_small_v081_e5_delta_sweep/config.toml](../experiments/sava_small_v081_e5_delta_sweep/config.toml).

**SUMMARY.** **Both halves of the hypothesis confirmed, and the workstream is now
closed.** (1) On the benign daterange rollout the outlet over-prediction shrinks
**monotonically as δ grows**, converging toward MSE at `δ = 5` — the δ-tail
mechanism is real, so E4's `δ = 0.5` really was too soft on the tail. (2) But δ
**does not fix the instability**: every cell's 32 fixed-horizon anchors still
diverge (`frac_gt2 = 1.0`, final RMSE 1e12–1e25), and the intrinsic amplification
is **δ-invariant** (`final_amp ≈ 11.2–12.0`, `final_mb_gain = 21.946` to 4 s.f.
in *all* five cells, identical to E1). The best the loss knob can do (δ=5 ≈ MSE)
merely reproduces E1, which was already unstable. **This decisively closes the
loss-retuning workstream** (the "if even large δ still diverges" branch of the
E5 plan): the loss shapes the benign-path over-prediction but is orthogonal to
the rollout-instability mechanism. Teacher-forced 1-step is strong and
δ-invariant throughout (`val_q_1step` 0.0136–0.0150, spatial `river_q` NSE
median 0.93–0.97).

**The δ ladder (daterange outlet = node1_r1, true max 122.4):**

| δ | outlet pred/true | pooled peak_ratio | pooled PBIAS | pooled KGE | per-node NSE median / p10 / mean | final_amp | fixed-horizon |
|---|---|---|---|---|---|---|---|
| 0.25 | **32.9×** | 25.3 | +116% | −5.06 | 0.962 / −1.19 / −5.5 | 11.52 | all diverge (1e16) |
| 0.5 (=E4) | **23,557×** | 23,693 | +39,189% | −4,751 | 0.965 / −2,755 / −3.0e6 | 11.17 | all diverge (1e13) |
| 1.0 | **862×** | 11,417 | +9,763% | −1,634 | 0.971 / −2.17 / −3.6e5 | 11.71 | all diverge (1e16) |
| 2.0 | **92.7×** | 160 | +243% | −16.0 | 0.929 / −3.16 / −44.8 | 11.97 | all diverge (1e25) |
| 5.0 | **2.72×** | 3.48 | +93% | **−0.90** | 0.964 / **−0.62** / **+0.04** | 11.76 | all diverge (1e16) |
| *E1 (MSE ref)* | *1.9×* | *2.29* | *+46%* | *0.577* | *0.973 / 0.772 / 0.884* | *11.5* | *all diverge (1e23)* |

From `δ = 0.5` upward the trend is cleanly monotone (23,557 → 862 → 92.7 → 2.72),
asymptoting to — but never quite reaching — the E1 MSE quality (δ=5 outlet 2.72×
& KGE −0.90 vs MSE 1.9× & KGE 0.577). `δ = 5` also has the best per-node tail
(p10 −0.62, mean +0.04, closest to E1), and its `amp`/`mb_gain` (11.76 / 21.9)
match E1 exactly, confirming `δ = 5 ≈ MSE`.

**IMPROVEMENTS.**
- **δ-tail mechanism CONFIRMED (evidence).** The monotone δ=0.5→5 collapse of the
  outlet over-prediction (23,557× → 2.72×) and pooled peak_ratio (23,693 → 3.48)
  is exactly the E4 prediction: larger δ ⇒ more of the residual range is
  quadratic ⇒ stronger restoring gradient on large errors ⇒ less benign-path
  over-shoot. The `δ ≥ 1` sub-trend (862 → 92.7 → 2.72) is the cleanest evidence
  because peak-weighting is inert there (see caveat), isolating pure δ.
- **1-step fit preserved and δ-invariant** — `val_q_1step` 0.0136–0.0150 across
  the whole ladder; the loss reshaping never harms next-step skill.

**DEGRADED / FAILURE MODES.**
- **δ does NOT stabilise the rollout (the decisive negative result).** All 5
  cells: `frac_gt2 = 1.0` (every anchor diverges every epoch), final fixed-horizon
  RMSE 1e12–1e25, final peak_ratio 1e13–1e25. No δ keeps the stiff anchors
  bounded. Even the MSE-like `δ = 5` only *matches* E1, which is itself unstable.
- **Amplification is completely δ-invariant** — `final_amp` 11.2–12.0 and
  `final_mb_gain = 21.946` (identical to 4 s.f.) in all cells. The actual q→h
  amplification that drives the blow-up does not respond to the loss knob at all.
  This is the single most decisive datum: **the loss cannot touch the mechanism.**
- **δ = 0.5 produces negative outlet flow** (daterange `river_q_pred` min −1,061
  m³/s) — the same unphysical-flow pathology as E3, reinforcing the un-floored
  propagating-state gap (TODO physics-floor item).

**HYPOTHESES.**
- **Loss-retuning is orthogonal to rollout stability — WORKSTREAM CLOSED
  (evidence).** Two independent signals: (a) the δ-invariant `amp`/`mb_gain`, and
  (b) uniform anchor divergence across the whole ladder. The loss moves *where the
  benign trajectory sits* (over-prediction magnitude) but not *whether the rollout
  is stable*. Consistent with DECISIONS.md (stability lives in the rollout
  operator, not the objective) and with E4's disentangling conclusion.
- **Divergent-magnitude is chaotic / not reproducible (evidence, caveat).** E4 and
  E5-hps2 are the **same config** (Huber δ0.5, same LR) yet the outlet ratio is
  286× (E4) vs 23,557× (E5) — an ~80× spread between identical configs. The
  absolute magnitude at the unstable end is seed/chaos-sensitive; **only the
  qualitative δ trend is trustworthy**, not the precise ratios. (This also
  retro-cautions the E4 "286×" number.)
- **Peak-weighting went inert for δ ≥ 1 (anomaly, needs an engineering check —
  speculation).** `final_c_peak`/`final_w_mean`/`final_w_max` = 0.57/1.03/4.0 for
  δ∈{0.25,0.5} but **0/1/1** for δ∈{1,2,5}, splitting exactly at δ=1 even though
  `peak_lambda`/`peak_w_max` are fixed across all cells and the peak weight is
  δ-independent by construction ([src/preprocess.jl](../src/preprocess.jl#L468),
  [src/strategy.jl](../src/strategy.jl#L199)). This is a *diagnostic-reporting*
  split at worst (final-batch had no peak content) or a δ/peak-weight coupling at
  worst; it does not change the conclusion (the δ≥1 sub-trend is monotone with
  peak-weighting uniformly off), but it warrants a look before any future
  peak-weighted run. Flag for engineering.

**RECOMMENDATIONS.**
1. **Close the loss-retuning workstream.** δ (and, from E4, λ) cannot stabilise
   the rollout; `amp`/`mb_gain` are loss-invariant. Do not run a full λ/γ/w_max
   peak sweep until the rollout is stable. If a loss must be picked now, **use MSE**
   (δ=5 only asymptotes toward it and stays slightly worse).
2. **The priority is training-time error correction against exposure bias** — this
   is exactly what **E6** (`rollout_grad ∈ {full_bptt, detached, pushforward}`,
   already prepped) tests. E5 is the negative control that makes E6 the clear next
   step: the mechanism (`amp`) is untouched by the loss, so it must be attacked in
   the rollout gradient / state exposure, not the objective.
3. **Enforce `q ≥ 0` on the propagating state** — δ=0.5's −1,061 m³/s outlet flow
   re-confirms the un-floored decoder/state-q gap (TODO physics-floor item).
4. **Engineering: check the δ≥1 peak-weight-inert anomaly** (c_peak→0, w_max→1 at
   δ=1) before the next peak-weighted run.
5. **Report metric caveat:** at the unstable end, absolute over-prediction ratios
   are chaotic (E4 286× vs E5 23,557× same config). Trust trends and the
   δ-invariant `amp`/`mb_gain`, not single divergent magnitudes.

## E4 — single Huber baseline at a sane LR — `sava_small_v081_e4_huber_baseline`

**NAME:** `sava_small_v081_e4_huber_baseline` (single train run, no autotune;
peak-weighted Huber `loss_type = "huber"`, `peak_delta = 0.5`, `peak_lambda = 2`,
`peak_w_max = 4`, full `[1,2,5,8,10]` curriculum, 8×64 / mlp 2, 75,009 params,
250 epochs). **LR hand-set to the known-stable E1/E2 value `lr_start = 1.3457e-4`**
(NOT autotuned) so the *only* change vs E1 is MSE→Huber. Config:
[experiments/sava_small_v081_e4_huber_baseline/config.toml](../experiments/sava_small_v081_e4_huber_baseline/config.toml).

**SUMMARY.** Teacher-forced 1-step is strong and matches E1 (`val_q_1step`
0.0140, spatial `river_q` NSE **0.973**, rmse 0.10). But the 30-step free rollout
is **unstable from epoch 2** (`val_peak_ratio = 1e24`, `Inf` RMSE) and
`val_peak_ratio_frac_gt2 = 1.0` at **every** epoch — all 32 anchors diverge at all
epochs. The final-epoch model is fully blown up (fixed `val_rmse = 6.8e12`,
`peak_ratio = 1.6e13`, every anchor 1e11–1e13 regardless of start-flow
percentile). `best_epoch = 104` is merely the least-bad diverging epoch
(`val_rmse = 14,899`, peak_ratio still **37,281**).

**⚠ Direction: explosive over-prediction (opposite of E3).** The best-epoch
daterange outlet rollout **over-predicts by ~290×**: `river_q_pred` max **35,012**
/ mean **4,023** vs true max **122** / mean **21.7**. This is the E1/E2 blow-up,
**not** the E3 collapse. Pooled `river_q_performance`: KGE **−76.4**, PBIAS
**+2092%**, peak_ratio **163**, r 0.52. Yet median per-cell `river_q` NSE is
**0.973** — most cells track well; a subset of (high-flow-start) nodes explode and
dominate the pooled sums. `river_h` broken as before (spatial NSE **−36.9**,
peak_err 9.6 m). Volume budget diverges (pbias +35,557%, drift 9.2e5 m³/step).

**⚠ The instability is spatially localized to the downstream / high-drainage
nodes.** The divergence is **not** network-wide. Along the upstream-area ladder
(daterange peak pred/true ratio, outlet→headwater): r1 outlet **286×** (35,012 vs
122), r2 **0.9**, r3 **1.3**, r4 **1.0**, r5 headwater **0.8** — only the outlet
explodes; every other rung tracks truth. The per-node `river_q` distribution
confirms it: **NSE median 0.973 but p10 −74.6, mean −827**; rmse median 0.10 vs
mean 87.8 (p90 28). So ~the worst 10% of nodes (the highest-drainage/most
downstream) carry the entire blow-up; the pooled KGE −76 / peak_ratio 163 are
**outlet-dominated artifacts**, and the "all 32 anchors diverge to 1e11–1e13" is
consistent with a *single* exploding node (peak_ratio maxes over nodes, so one
poisoned outlet contaminates every anchor's score). **Mechanism (evidence +
interpretation):** discharge is spatially cumulative — the routing operator sums
upstream q into each node ([src/gnn.jl](../src/gnn.jl#L310)), so a per-node
fractional over-prediction invisible in a headwater accumulates additively
downstream, and the outlet (largest drainage area, largest `postscale_q`,
`upstream_q`-dominated `net_flux`) is where the geometric per-step amplification
(`amp ≈ 11.9`, `mb_gain ≈ 21.9`) manifests first and hardest. Spatial
accumulation × temporal amplification, both maximal at the outlet.

**IMPROVEMENTS.**
- **Disentangling achieved (the point of E4).** The E3 vs E4 **direction** flip
  (collapse→0 vs explode→+∞) is **LR-driven**: same loss, only the LR differs
  (0.012 vs 1.3e-4). And the **stiff fixed-horizon anchors diverge under both MSE
  (E1) and Huber (E4)** — that intrinsic instability is loss-independent
  (`frac_gt2 = 1.0` from epoch 2, all-anchor 1e11–1e13 in E4; 1e23 in E1).
- **1-step fit fully preserved under Huber** — `val_q_1step` 0.0140 ≈ E1 0.0144;
  spatial `river_q` NSE median 0.973 = E1. The loss swap does not harm next-step
  skill, and `amp`/`mb_gain` are identical to E1 (11.9/21.9 vs 11.5/21.9) — the
  learned 1-step operator is the same; only the multi-step behaviour differs.
- **Clean run, no instability counters tripped** — `n_nonfinite_skips = 0`,
  `n_backoffs = 0`, `stopped_early = false`; the divergence is a *model* property,
  not an optimiser failure.

**⚠ CORRECTION to the initial read: Huber IS worse than MSE on the benign
daterange (same LR).** The fixed-horizon anchors diverge under both losses, but
the **daterange free trajectory does NOT** — and here Huber is dramatically worse:

| | E1 (MSE) | E4 (Huber δ0.5 λ2) |
|---|---|---|
| daterange outlet pred/true (max) | 228 / 122 = **1.9×** | 35,012 / 122 = **286×** |
| per-node `river_q` NSE median / p10 / mean | 0.973 / **0.772** / **0.884** | 0.973 / **−74.6** / **−827** |
| pooled KGE / peak_ratio | 0.577 / 2.29 | −76.4 / 163 |

At the **same LR**, MSE's daterange stays bounded (1.9×, every node fine) while
Huber's blows up ~150× more at the outlet with a catastrophic downstream tail.
So the claim "loss is not a stability lever" holds **only for the stiff-anchor
instability**; for the benign long rollout, **Huber actively hurts**.

**DEGRADED / FAILURE MODES.**
- **Huber daterange rollout ~150× worse than MSE at the same LR** (286× vs 1.9×
  outlet; per-node NSE p10 −74.6 vs +0.77). The loss switch destabilises the
  benign free rollout that MSE keeps bounded.
- **Rollout unstable from epoch 2, never recovers** — not a late-training
  degradation; the MB rollout operator is unstable across the whole run
  (`final_amp = 11.9`, `final_mb_gain = 21.9` — q→h error amplification ~12–22×).
- **Explosive over-prediction at every anchor** — unlike E3 (bounded/collapsed),
  E4 diverges from **all** start-flow percentiles (0.02–0.98), so at this LR the
  fixed-horizon instability is **not** conditional on high-flow starts.
- **`river_h` still decoupled** (spatial NSE −36.9) — the q→h coupling amplifies
  rather than damps, consistent with fully-implicit `mb_theta = 1`.

**HYPOTHESES.**
- **E3 collapse was LR-driven, not Huber-driven (evidence, high confidence).**
  The only difference between E4 (diverge → +∞) and E3 (collapse → 0) at the same
  loss is the LR (1.3e-4 vs 0.012, ~90×). Therefore the ~90× LR pushed E3 into the
  zero attractor; Huber itself does not cause collapse. This retires the
  "Huber-driven collapse" branch of the E3 read-out.
- **Loss is not a lever for the STIFF-anchor instability, but IS for the benign
  daterange (evidence).** Fixed-horizon anchors diverge under both MSE and Huber
  (loss-independent intrinsic instability). But MSE keeps the benign daterange
  bounded (1.9×) where Huber explodes (286×) — so the loss shape does matter for
  the trained multi-step dynamics even though the 1-step operator is identical.
- **Likely culprit is the Huber δ linear tail, NOT the peak-weight λ
  (interpretation, testable).** `δ = 0.5` in normalized space (σ≈1) puts all
  high-flow residuals in Huber's **linear** regime → Huber ≈ MAE there → a much
  **weaker restoring gradient on large errors** than MSE's quadratic tail. In a
  free rollout the outlet over-prediction is under-corrected and drifts; with
  spatial accumulation (routing sums upstream q) the under-correction is worst
  exactly where errors are largest (the outlet) → 286×. The peak-weight λ is
  **not** the driver: thresholds are **per-node relative** (each node's own
  98th-pct/IQR, [src/preprocess.jl](../src/preprocess.jl#L489)) in normalized
  (area-scaled) space, so downstream is not systematically up-weighted, and the
  weighting is nearly dormant (`w_mean = 1.0005`, `w_max = 2.72`,
  `c_peak = 0.038`). This rebuts the "downstream is higher → up-weighted"
  mechanism specifically, while confirming the broader "Huber params matter".
- **Instability is intrinsic to the rollout operator (evidence + speculation).**
  `amp ≈ 12`, `mb_gain ≈ 22`, fully-implicit `mb_theta = 1`, divergence from
  epoch 2 → the MB kinematic-wave update magnifies q→h errors geometrically over
  the horizon (the amplification metrics are evidence; the exact route is
  speculation).
- **The single benign daterange trajectory hides it (evidence).** Median per-cell
  NSE 0.973 vs pooled KGE −76 / peak_ratio 163 — exactly the "don't trust one
  benign trajectory" caution: most nodes track, a few (high-drainage) explode and
  dominate.

**RECOMMENDATIONS.**
1. **Prefer MSE over Huber until the rollout is stable** — at the same LR, MSE
   keeps the benign daterange bounded (1.9×) while Huber explodes (286×). Do not
   pursue peak-weighted Huber for peak accuracy until stability is solved; if
   Huber is revisited, it is the **δ**, not λ, that needs attention.
2. **(Optional, cheap) δ-vs-λ disentangling sweep** — if the Huber daterange
   regression matters, a 4-cell run at lr = 1.3e-4 isolates the cause:
   `λ=0` (peak-weight OFF) × `δ ∈ {0.5, 2, 5}`, plus one `λ=2, δ=0.5`.
   Prediction (mine): `λ=0, δ=0.5` still worse than MSE and large δ → recovers
   toward MSE (confirms **δ linear tail**); if instead `λ=2` ≫ `λ=0`, the
   **peak-weight** mechanism is vindicated. Read-out = daterange outlet ratio +
   per-node NSE p10, not pooled scalars.
3. **Do NOT lower `mb_theta` — already swept, θ=1 is the most stable.** The
   archived `sava_small_v081_theta_sweep` (θ ∈ {1, 0.95, 0.75, 0.5, 0.25, 0.05,
   0}) shows outlet daterange ratio degrades monotonically as θ drops: θ=1 **1.69**
   (best), θ=0.5 6.9, θ=0.25 **6.5e11** (blowup), θ=0.05 5.1e4, θ=0 67. This
   matches [notes/mass_balance_stability_notes.md](notes/mass_balance_stability_notes.md)
   §4 — the fully-implicit term *is* the rollout governor; lowering θ reintroduces
   a one-step feedback delay (CFL-like growth). So θ=1 is correct; the amplification
   `amp ≈ 12` is not fixable by θ.
4. **Prioritise a training-time error-correction mechanism (top lever)** — the
   remaining, un-swept inference-stability levers target autoregressive **exposure
   bias** (the model never sees its own compounding errors during teacher-forced
   1-step training): (a) **rollout noise injection** (`strategy.noise_scale > 0`,
   currently 0) to teach self-correction; (b) **detached / pushforward rollout
   gradient** (TODO §3); (c) **longer curriculum horizons / more rollout epochs**.
   Read-out: does the outlet/high-area ladder ratio stay O(1) over the full
   daterange, not just the pooled scalar?
5. **Pair with the `q ≥ 0` floor on the propagating state** ([TODO.md](TODO.md)) —
   prevents the E3-style negative-flow degenerate branch under other LRs.
6. **Report a downstream/area-weighted stability metric, not pooled sums** — E4's
   pooled KGE −76 / peak_ratio 163 are dominated by the single outlet while median
   node NSE is 0.973. Track the per-node distribution (median + p10) and an
   outlet/high-area-node rollout score; a high median NSE alone must never be read
   as rollout success.

---

## E3 — peak-weighted Huber λ-sweep — `sava_small_v081_e3_huber_lambda`

**NAME:** `sava_small_v081_e3_huber_lambda` (6-run `box` hparsearch,
`train.strategy.peak_lambda ∈ {0, 0.5, 1, 2, 4, 8}` = hps1…hps6; `loss_type =
"huber"`, `peak_delta = 0.5`, `peak_w_max = 4.0`, full `[1,2,5,8,10]` curriculum,
8×64 / mlp 2, 250 epochs). **LR autotuned (Step 0, 20 inits, seeded):
`lr_start = 0.012`, `grad_clip = 1.0`, `batch_size = 32`.** Config:
[experiments/sava_small_v081_e3_huber_lambda/config.toml](../experiments/sava_small_v081_e3_huber_lambda/config.toml).

**SUMMARY.** All 6 cells trained and all diagnostics wrote (the first fully clean
run of the peak-accuracy tooling after the autotune/parser fixes). Teacher-forced
1-step is accurate (`val_q_1step ≈ 0.0133`, as good as E1). For the first time
ever the **free rollout is "bounded"** — all 32 fixed-horizon anchors finite
(median RMSE ~0.9) across every cell, vs all-Inf in E1/E2. **But this is a
degenerate collapse, not learned stability:** the model drove discharge to ~zero.

**⚠ Read-the-magnitude lesson.** "Bounded" ≠ stable. The daterange rollout shows
`river_q_pred` max ≈ 5 / mean ≈ 1.8 vs **true max 122 / mean 21.7** (a ~12×
under-prediction even for the best cell), with **unphysical negative flows**
(≈ −6). It's bounded only because predicting ~0 is trivially bounded; spatial
`river_q` NSE is negative (−5.3, worse than climatology). Always cross-check
fixed-horizon RMSE against pred-vs-true magnitude + pooled PBIAS/peak_ratio.

**λ table (teacher-forced + rollout eval):**

| hps | λ | pooled KGE | outlet KGE | pooled PBIAS | pooled r | c_peak | rmse_high | best_ep |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | −0.583 | −0.728 | −108% | −0.16 | 0.0 | — | 69 |
| 2 | 0.5 | −0.186 | −0.443 | −74% | 0.10 | 0.788 | 4.00 | 138 |
| 3 | 1 | −0.030 | −0.361 | −61% | 0.21 | 0.005 | 52.7 | 72 |
| **4** | **2** | **+0.356** | −0.230 | **−30%** | **0.49** | **0.964** | 3.43 | 124 |
| 5 | 4 | −0.009 | −0.351 | −60% | 0.23 | 0.911 | 0.93 | 225 |
| 6 | 8 | −0.152 | −0.424 | −71% | 0.12 | 0.386 | 0.92 | 185 |

**IMPROVEMENTS.**
- **Tooling works end-to-end.** Autotune (20 seeded inits, robust median →
  `lr_start = 0.012`), the parser fix (grad_clip propagates), and all Tier-1/2
  diagnostics wrote for every cell. The prior blockers are cleared.
- **λ=2 is a clear non-monotonic optimum** on every whole-hydrograph metric
  (pooled KGE +0.356 vs ≈ −0.02 neighbours — beyond the ~0.15 seed-noise band;
  PBIAS −30% vs −60–108%; r 0.49). Higher λ nudges the mean prediction up
  (0.49 → 1.84), partially counteracting the collapse — which is *why* KGE peaks
  at λ=2. So the λ signal is real but only measures "how much the peak weight
  offsets the collapse", not genuine peak skill.

**DEGRADED / FAILURE MODES.**
- **Rollout collapse-to-zero** (the headline) — degenerate under-prediction,
  negative flows, spatial NSE negative. Mirror image of E1/E2's over-predict →
  +Inf. Peak-weighting-on-1-step cannot fix an autoregressive collapse.
- **`river_h` catastrophically broken** — spatial NSE −5.7e6, predicted head
  exploding while q collapses; q and h have **decoupled** despite the MB coupling
  (worse than E1's −9.9).
- **Degenerate outlet** — outlet-gauge `r` is identical (−0.171) across all six
  cells: a near-flat outlet prediction.

**HYPOTHESES.**
- **Triple confound (evidence).** E3 changed loss (MSE→Huber), LR (1.3e-4→0.012,
  ~90×), **and** the LR was tuned on MSE, not Huber — autotune's range test drops
  `loss_type`/`peak_delta` and silently tunes MSE
  ([TODO.md](TODO.md); [scripts/lr_range_test.jl](../scripts/lr_range_test.jl)
  `make_model_loader`). So even "we re-tuned for Huber" is false. The ~90× LR
  jump + MSE-scaling is the prime suspect for the collapse. **E4 isolates the
  loss** by holding lr at the E1/E2 value.
- **Peak-weighting question is unanswerable while collapsed** — λ=2 only "wins" a
  bad lot; do not read the λ sweep as evidence for/against peak-weighting until
  the model is in a non-degenerate regime.

**RECOMMENDATIONS.**
1. **Do NOT promote any λ setting to the full basin** — λ=2 wins a collapsed
   regime; the result is an artifact.
2. **Run E4 (loss-vs-LR disentangling)** — single Huber run at lr ≈ 1.3e-4.
   Decides whether the collapse is LR- or Huber-driven. **→ DONE (see E4):
   LR-driven.** At lr 1.3e-4 Huber diverges upward like E1/E2; the E3 collapse
   was the ~90× autotuned LR, not the loss.
3. **Fix autotune loss-blindness** (forward `loss_type`/`peak_delta` to the range
   test) and **enforce `q ≥ 0`** at the decoder (negative flow is unphysical) —
   both in [TODO.md](TODO.md).
4. **Inference-stability remains the top lever** — loss/LR moved the attractor
   (+∞ → 0) but neither gives a faithful rollout; prioritise noise / detached
   rollout. *(Correction 2026-09-12: `mb_theta < 1` is NOT a lever — the archived
   `theta_sweep` shows θ=1 is the most stable, lower θ diverges. See E4 rec #3.)*

## E1 — diagnostic baseline — `sava_small_v081_e1_diag`

**NAME:** `sava_small_v081_e1_diag` (single MSE run; S2 winner: increment
h-loss, full `[1,2,5,8,10]` curriculum, `grad_clip = 1.0`, 8×64 / mlp 2, 75,009
params, 250 epochs; LR reused from autotuned `mb_sweep`). Config:
[experiments/sava_small_v081_e1_diag/config.toml](../experiments/sava_small_v081_e1_diag/config.toml).

**SUMMARY.** Purpose was to harvest the new diagnostics and test the S2
conditional-instability hypothesis. Teacher-forced discharge fit is strong
(`val_q_1step` 0.0144, spatial `river_q` NSE 0.973). But the 30-step free
rollout diverges from **all 32 anchors** (`fixed_rmse = Inf`), and Tier-2
selection metrics reveal only mediocre skill even on the bounded path
(pooled KGE 0.577, outlet KGE **−0.043**, outlet PBIAS +46%, date-range peak
overshoot 1.9×). `river_h` remains broken (spatial NSE −9.9).

**IMPROVEMENTS.**
- **New Tier-2 `river_q` metrics now available** — pooled vs outlet-gauge
  KGE/r/α/β/MAE/PBIAS/peak_error/FHV, plus per-anchor fixed-horizon CSV and
  `peak_ratio_frac_gt2` / `rmse_highflow`. First run to expose gauge-level skill.
- **`peak_delta ≈ 0.5` harvested for E3** (evidence). Per-cell standardised
  `river_q` RMSE is heavy-tailed: median 0.098, mean 1.16, p90 2.0, std 3.56.
  A Huber knee ~0.5 keeps the bulk quadratic while linearising the extreme-cell
  tail. **Confirms the heavy-tail hypothesis on the small basin** (previously
  only asserted for the full basin).

**DEGRADED / FAILURE MODES.**
- **S2 conditional-instability hypothesis REFUTED (evidence).** The per-anchor
  CSV shows **all 32 anchors → Inf** with *no* dependence on start-flow
  percentile: the 2.2-percentile low-flow anchor (idx 19) blows up exactly like
  the 98.5-percentile high-flow anchor (idx 12). Divergence is **unconditional
  across initial states**, not high-flow-triggered as I inferred from the single
  S2 trajectory. Only 5 / 250 epochs produced a finite (<1e6) fixed-horizon RMSE.
- **Poor outlet skill (evidence).** Outlet-gauge KGE −0.043 (worse than the mean
  baseline), PBIAS +46%, FHV +44% — systematic over-prediction concentrated at
  the outlet even where the rollout stays bounded.

**HYPOTHESES.**
- **~~Two rollout paths disagree from the same start~~ — RESOLVED 2026-09-07
  (not a code discrepancy).** I originally hypothesised a code mismatch because
  the 222-step date-range rollout stays bounded (pred q ∈ [3.9, 228.6]) while
  the 30-step anchor rollout → Inf, assuming anchor 1 ≈ the date-range start.
  Engineering's same-start regression ([TODO.md](TODO.md)) shows the two paths
  **agree to tolerance from an identical seed state** and both use the restored
  best-epoch checkpoint. **The inferred "anchor 1 ≈ date-range start" premise was
  wrong** — the bounded trajectory and the divergent anchors are genuinely
  different initial states/forcings. Net: the fixed-horizon divergence is a real
  model-instability signal, not a measurement artifact, and it is now safe to
  trust `fixed_horizon.*` as a faithful (if uniformly damning) instability metric.
- **`h_loss_weight` not directly measurable here (evidence).** The MSE run does
  not emit the huber-only per-channel grad-norm diagnostic; proxy from loss
  magnitudes `val_q_1step` 0.0144 vs `val_h_1step` 0.848 (~59×). The Step-0
  unweighted-Huber autotune run will give the real per-channel grad norms.

**RECOMMENDATIONS.**
1. **~~Reconcile the two rollout paths~~ — DONE 2026-09-07.** Engineering
   confirmed the paths agree from the same seed state and use the restored
   best-epoch checkpoint; the fixed-horizon divergence is genuine model
   instability, not a code mismatch ([TODO.md](TODO.md)). Fixed-horizon metrics
   are now trusted as an instability signal.
2. **Prioritise an inference-stability lever over peak accuracy (now the top
   open item)** — no config yet yields a stable free rollout; `mb_theta < 1`
   (damps the confirmed `val_amp ≈ 11.5` q→h amplification), noise injection, or
   the detached-rollout trick (TODO item 3). *(Correction 2026-09-12: the
   `mb_theta < 1` suggestion is superseded — the archived `theta_sweep` shows θ=1
   is the MOST stable and lowering θ worsens the rollout, θ=0.25 catastrophically.
   Pursue noise / detached rollout, not θ. See E4 rec #3.)*
3. **E3 still worth running** for the peak signal, but expect its fixed-horizon
   numbers to diverge for every λ cell (so they can't discriminate); select on
   teacher-forced peak diagnostics and update its `peak_delta` from `1.0` to
   `≈0.5`.

## E2 — grad_clip A/B — `sava_small_v081_e2_gradclip`

**NAME:** `sava_small_v081_e2_gradclip` (3-run `box` hparsearch,
`train.grad_clip ∈ {1.0, 0.5, 0.1}` = hps1/hps2/hps3; else E1/S2-winner config,
MSE, full curriculum). Config:
[experiments/sava_small_v081_e2_gradclip/config.toml](../experiments/sava_small_v081_e2_gradclip/config.toml).
Run before the E1-derived revised recommendations could be applied.

**⚠ Measurement note.** An earlier "hps3 = 32/32 finite anchors" reading was a
**false positive** from filtering anchors by the literal string `Inf`: hps3's
anchor RMSEs are finite-but-astronomical (1e10–1e12), i.e. diverged *below* the
Float32 overflow threshold, not stable. **All three cells diverge.** Filter
fixed-horizon anchors by *magnitude* (e.g. `< 10×` truth peak), never by `Inf`.

**SUMMARY.**

| clip | pooled KGE | outlet KGE | outlet PBIAS | pooled peak_ratio | final peak_ratio | anchor RMSE scale | best_val_rmse | n_backoffs |
|---|---|---|---|---|---|---|---|---|
| 1.0 (hps1) | **0.736** | **0.406** | 24.9% | 1.65 | 1.5e19 | Inf (overflow) | 3.80e6 | 0 |
| 0.5 (hps2) | 0.701 | 0.228 | 31.7% | 1.55 | 4.4e27 | Inf (overflow) | 4.73e5 | 0 |
| 0.1 (hps3) | 0.684 | 0.088 | 23.0% | 3.10 | 4.4e11 | 1e11 (finite, diverged) | 1769 | 0 |

**IMPROVEMENTS.** None actionable — no clip value fixes the divergence, and the
default (1.0) is already the best on skill.

**DEGRADED / FAILURE MODES.**
- **grad_clip does NOT fix the free-rollout divergence (evidence).** All three
  cells diverge 11–27 orders of magnitude over 30 steps. Tighter clipping lowers
  the blow-up *magnitude* (1e19 → 1e11) but never removes it. Confirms the
  divergence is an **inference-time rollout-operator** property, not a
  training-gradient effect a clip can cure.
- **Tighter clipping actively hurts skill (evidence).** Monotonic pooled-KGE
  degradation 0.736 → 0.701 → 0.684 as clip tightens; outlet KGE collapses
  0.406 → 0.088 (approaching no-skill). **Keep `grad_clip = 1.0`.**

**HYPOTHESES.**
- **Lever-resistant structural instability (evidence, accumulating).** Curriculum
  (S2) and now grad_clip (E2) both fail to stabilise the free rollout — it is
  intrinsic to the learned MB rollout operator, reinforcing the inference-stability
  priority.
- **Large seed variance (evidence).** E2-hps1 and E1 are the *identical* config
  yet differ pooled KGE 0.736 vs 0.577 (best_epoch 56 vs 37, peak_ratio 1.65 vs
  2.29) — a ~0.15 KGE spread from RNG alone. Echoes the S2 replicate spread.
  **Implication:** treat single-run KGE differences below ~0.15 as noise; compare
  E3 λ cells with this band in mind (consider replicates). *Caveat:* assumes only
  RNG differs between E1 and E2-hps1 (no seed pinning / config drift) — worth
  confirming.

**RECOMMENDATIONS.**
1. **grad_clip is settled — keep 1.0**; no further grad_clip experiments.
2. **Escalate the inference-stability workstream** (mb_theta / noise / detached
   rollout) above peak accuracy.
3. **Carry the seed-variance band into E3 selection** — don't over-read small
   KGE gaps.

## Small-basin stability-lever sensitivity — `sava_small_v081_s2_stability`

**NAME:** `sava_small_v081_s2_stability` (8-run `box` hparsearch, small Sava
basin, MB on, `mb_theta = 1.0`, 8 layers / hidden 64 / mlp 2, 75,009 params,
250 epochs). Config:
[experiments/sava_small_v081_s2_stability/config.toml](../experiments/sava_small_v081_s2_stability/config.toml).

**⚠ Validity caveat — read first.** The intended 2×2×2 design (grad_clip ×
h_loss_scale × curriculum) did **not** execute as specified. All 8 runs trained
with `grad_clip = 1.0`; the `grad_clip = 0.1` arm was silently ignored (see
HYPOTHESES → *bug 1*). The search therefore reduced to a **2×2 factorial with 2
replicates** (h_loss_scale × curriculum), which is still informative but leaves
the grad_clip question **unanswered**. Run→lever mapping (from each run's saved
`model/train_settings.toml`):

| run | h_loss_scale | curriculum | grad_clip (actual) |
|---|---|---|---|
| hps1, hps3 | absolute  | full `[1,2,5,8,10]` | 1.0 (both) |
| hps2, hps4 | increment | full `[1,2,5,8,10]` | 1.0 (both) |
| hps5, hps7 | absolute  | short `[1,2,4]`     | 1.0 (both) |
| hps6, hps8 | increment | short `[1,2,4]`     | 1.0 (both) |

**SUMMARY.** Teacher-forced one-step **discharge** fit is excellent and nearly
identical across *all* 8 runs (`val_q_1step ≈ 0.013–0.016`). Everything else
splits sharply on two factors:

| run | h_scale · curric | val_q_1step | val_rollout | best_val_rollout | val_h_1step | fixed_horizon best_val_rmse | final_peak_ratio | max_grad_norm | n_backoffs | best_epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| hps1 | abs · full  | 0.0151 | 0.0673 | 0.0319 | 0.638 | 1.22e7 | 1.09e20 | 1.18e4 | 0 | 119 |
| hps3 | abs · full  | 0.0155 | 0.0626 | 0.0319 | 0.622 | 7.13e5 | 1.20e28 | 1.32e4 | 0 | 9 |
| hps2 | inc · full  | 0.0151 | **0.0262** | **0.0135** | 0.954 | 2.47e5 | 2.85e32 | 6.20e5 | 2 | 17 |
| hps4 | inc · full  | 0.0150 | **0.0243** | **0.0135** | 0.935 | 6.36e6 | 9.52e30 | 1.35e3 | 0 | 43 |
| hps5 | abs · short | 0.0136 | 31.68 | 3.237 | 148.9 | 4.29e6 | 2.83e6 | 2.49e9 | 2 | 221 |
| hps7 | abs · short | 0.0141 | 185.7 | 2.386 | 150.8 | 1.56e6 | 6.68e11 | 1.05e9 | 7 | 8 |
| hps6 | inc · short | 0.0134 | 130.4 | 0.203 | 143.0 | 5.77e5 | 1.61e9 | 4.09e7 | 8 | 21 |
| hps8 | inc · short | 0.0133 | 12.84 | 0.223 | 143.9 | 1.25e5 | 5.00e7 | 3.96e6 | 12 | 34 |

Three headline results: (1) **`increment` beats `absolute`** on the full
curriculum (~2.6× lower rollout loss); (2) the **short `[1,2,4]` curriculum
diverges catastrophically** regardless of h-scale (rollout loss 13–186,
grad-norms up to 2.5e9, 2–12 backoffs); (3) the **fixed-horizon free rollout
diverged in _every_ run** — `best_val_rmse ≥ 1.2e5` and `peak_ratio` up to
1e32 even for the otherwise-converged full-curriculum runs.

**IMPROVEMENTS (vs the `absolute` baseline / archived expectation).**
- **`h_loss_scale = increment` clearly wins on the full curriculum.** Rollout
  loss 0.024–0.026 vs 0.063–0.067 for `absolute` (~2.6×), and best-val-rollout
  0.0135 vs 0.0319 (~2.4×). *Evidence:* hps2/hps4 vs hps1/hps3. This is
  consistent with [DECISIONS.md](DECISIONS.md) — increment removes the stiff
  q→h gradient amplification of the hard MB decoder — and matches the shipped
  `mb_sweep` choice (`h_loss_scale = "increment"`).
- **Discharge one-step skill is robust to every lever tested** (`val_q_1step`
  0.013–0.016 across all 8; spatial `river_q` NSE ≈ 0.97 for the full-curriculum
  runs, e.g. hps1 0.966, hps2 0.975). The discharge head itself is not the
  fragile part.

**DEGRADED / FAILURE MODES.**
- **Short `[1,2,4]` curriculum → training divergence.** rollout loss 13–186,
  `val_h_1step` 143–151 (vs ~0.6–0.95 full), grad-norms 4e6–2.5e9, 2–12 LR
  backoffs. Crucially the **discharge stays fine** (`val_q_1step ≈ 0.013`) while
  the **MB-derived depth `h` explodes** — the failure is in the autoregressive
  h/free-rollout path, not the discharge prediction. *Evidence:* hps5–8.
- **Fixed-horizon free rollout is unstable in all 8 runs**, including the
  "good" full-curriculum increment runs (hps2 `best_val_rmse` 2.47e5,
  `peak_ratio` 2.85e32; hps4 6.36e6). No epoch produced a stable 30-step,
  32-anchor free rollout. This is **not** a contradiction with the stable
  222-step date-range trajectory (see HYPOTHESES → *conditional instability*):
  the metric samples 32 start states incl. stiff high-flow ones, the date-range
  rollout samples one benign winter state. It *retro-weakens* the archived
  `mb_sweep` "finite 1906-step rollout" claim (also a single benign trajectory)
  and is the most important signal from this batch.
- **Huge replicate spread in the unstable regime:** the two `absolute · short`
  replicates give rollout loss 31.7 vs 185.7 — an order of magnitude apart at
  identical settings, confirming these runs sit in a chaotic/divergent basin.

**HYPOTHESES.** *(evidence vs speculation flagged)*
- **Bug 1 (evidence): the grad_clip axis never ran.** All 8 saved
  `train_settings.toml` show `grad_clip = 1.0`. Root cause traced in code: the
  hparsearch inline `TrainSettings(...)` constructor in
  [src/hparsearch.jl](../src/hparsearch.jl) omits `grad_clip` (also
  `lr_warmup_epochs`, `lr_peak_decay`), so the `train.grad_clip` override is
  written into the config dict but never consumed — it defaults to `1.0`. The
  single-run path ([src/run.jl](../src/run.jl) line 120) *does* read it, so this
  is specific to the search path. **This is a code bug for the engineering
  agent, not a config error** (the config's `search_space` was correct).
- **Short-curriculum divergence is a real effect, not a schedule artifact
  (evidence + speculation).** I checked the loop:
  [src/strategy.jl](../src/strategy.jl) `update_steps!` holds `steps[end]` and
  [src/training.jl](../src/training.jl) `curriculum_lr` holds `lr_final` for
  epochs beyond `sum(durations)` — so the `durations` sum (50) ≠ `epochs` (250)
  mismatch is handled gracefully (epochs 51–250 run at steps=4, LR at floor),
  *not* an exploding undefined schedule. *Speculation:* the shallow curriculum
  never trains the model at horizons >4, so it never learns to keep the
  MB-derived `h` bounded under accumulated error; at eval the free rollout then
  diverges. The full curriculum (up to 10 steps) does learn this. **Caveat:** the
  two arms are still not like-for-like — the short arm compresses all learning
  into 50 epochs then idles 200 at `lr_final`, confounding "shallower horizon"
  with "different LR budget."
- **Fixed-horizon instability — resolved *within this run*: a
  conditionally-unstable rollout operator, not a broken metric or a regression
  (evidence).** The apparent contradiction ("fixed-horizon blows up but the
  rollout is stable") dissolves once horizon length is ruled out: the *blown-up*
  rollout is the **shorter** one (30 steps) while the stable date-range
  trajectory is **222** steps (hps4: bounded, pred q ∈ [4.0, 110] vs truth
  [3.7, 122], ends 40.8 vs 26.8). Longer-horizon error accumulation therefore
  *cannot* be the cause. The only difference left is the **start state**: the
  date-range rollout is a single benign winter-low-flow draw (Jan 2), whereas
  the fixed-horizon metric launches **32 anchors** spread across the val split —
  including stiff spring/summer rising limbs — and aggregates by RMSE / max-ratio,
  so a single diverging anchor dominates. The metric is effectively a *"does any
  start state diverge?"* detector.
  - **Mechanism (evidence):** the q→h amplification is logged at `val_amp ≈
    11–14` every epoch ([amplification.csv](../experiments/sava_small_v081_s2_stability/sava_small_v081_s2_stability_hps4/metrics/amplification.csv)),
    vs analytic `mb_gain ≈ 21.9`. A per-step gain ~12 gives geometric growth
    `peak_ratio ≈ amp^H`: `12^30 ≈ 1e32`, matching the observed 1e21–1e29
    (Float32-capped to `Inf`). This is **multiplicative**, the signature of an
    unstable rollout *operator*, not additive error drift.
  - **State-dependence & the fragile channel (evidence):** `val_amp > 1` is
    benign in low-flow states (winter trajectory + the ≤10-step curriculum
    rollout stay bounded) but geometrically unstable from high-flow starts. It is
    the **h channel** that is chronically ill-behaved: even in the *stable*
    date-range run `river_h_pred` flickers 0 ↔ spurious (0.0, 0.92, 0.0, 0.13)
    and spatial `river_h` NSE is negative everywhere (e.g. hps2 −8.98). Whether h
    drags q to infinity depends entirely on the start state.
  - **Consequence for prior claims (evidence + inference):** this
    *retro-weakens* the archived `mb_sweep` "stable over 1906 steps" result —
    that too was a single benign trajectory and never demonstrated a globally
    stable operator; the same latent instability was almost certainly present but
    unsampled. It also **closes the earlier metric-stringency-vs-regression
    question without needing an `mb_sweep` re-run**: it is initial-condition
    coverage, confirmed within this run. The metric is not broken — it exposes
    what the old single-trajectory evaluation could not see.

**RECOMMENDATIONS.**
1. **Fix the grad_clip search bug first** (engineering): make
   `src/hparsearch.jl` thread `grad_clip`, `lr_warmup_epochs`, `lr_peak_decay`
   into `TrainSettings` (or have it reuse the same parser as `run.jl` to avoid
   drift). Until then, *no* hparsearch can vary those three fields — a latent
   trap for all future searches.
2. **Add a per-anchor fixed-horizon diagnostic** — highest priority; converts
   the instability story from strong inference to direct evidence. Log the
   fixed-horizon RMSE *per anchor* (not just the aggregate) alongside the flow
   percentile of each anchor's start state, for one full-curriculum run.
   Prediction: divergence concentrates in high-flow-start anchors while
   low-flow anchors stay bounded. This pinpoints the regime where the MB rollout
   operator loses stability — the exact target for the S3 stability / peak-loss
   work. (An `mb_sweep` re-run is *no longer needed* to disambiguate — the cause
   is established as initial-condition coverage, see HYPOTHESES.)
3. **Treat the conditional rollout instability as the primary open problem.**
   The q→h amplification (~12×/step, `val_amp`) is stable-in-mean but
   geometrically unstable from stiff high-flow states; damping it is what the
   `mb_theta` lever and the peak-weighted-loss workstream should target. Report
   `val_amp` and a high-flow-anchor rollout metric as first-class signals going
   forward, not the single benign date-range trajectory (which is
   under-powered and gave false confidence in `mb_sweep`).
4. **Re-run the intended grad_clip A/B** once bug 1 is fixed, on the full
   curriculum only (the short curriculum is a dead arm), `{1.0, 0.5, 0.1}` — to
   answer the original de-risking question for the full-basin remedy.
5. **Drop the short `[1,2,4]` curriculum** from further small-basin work; if
   curriculum depth is to be studied, hold total-epoch and LR budget constant
   across arms (e.g. `[1,2,4]` with `durations = [80,80,90]`) so it is a
   like-for-like comparison.
6. **Confirm `increment` as default** — this batch independently reproduces its
   ~2.5× rollout advantage; fold into the S3 peak-weighted-Huber baseline when
   that engineering lands.

---

# OLD STATUS AS OF 27-08-2026

*Everything below this header predates the introduction of these structured
status logs; it back-fills experiments run before 27-08-2026.*

---

## Mass-balance on/off A/B sweep — `sava_small_v081_mb_sweep`

Identical setup (8 layers, hidden 64, mlp 2, batch 8, 250 epochs, curriculum
`steps = [1,2,5,8,10]`, `lr_start ≈ 1.35e-4`, `grad_clip = 1.0`), varying **only**
`enforce_mass_balance`.

| Metric | MB on | MB off |
|---|---|---|
| final train / val loss | 0.0285 / 0.0242 | 0.0441 / 0.0438 |
| date-range rollout Q RMSE | **27.5** | ≈ 7.5×10⁵ |
| date-range rollout H RMSE | **6.55** | ≈ 1.1×10⁴ |
| full val rollout (1906 steps) | finite | Float32 overflow → Inf from step ≈1571 |

**Diagnosis:** teacher-forced training only ~1.8× worse without MB, but the
free-running rollout diverges exponentially. Without an algebraic anchor a small
consistent bias compounds multiplicatively. **The hard MB stabilises at
inference time.** Basis for the hard-constraint decision.

## θ-method sweep — `sava_small_v081_theta_sweep`

Explores the implicit/explicit/trapezoidal (θ) discretisation; `θ* = σ_h/(dt·σ_q)`
cancels the q↔h gradient stiffness. Default shipped: `mb_theta = 1.0` (fully
implicit). See [notes/mass_balance_stability_notes.md](notes/mass_balance_stability_notes.md).

**RESULT (backfilled 2026-09-12) — θ=1 is the most stable; lower θ diverges.**
7-cell box sweep `model.mb_theta ∈ {1.0, 0.95, 0.75, 0.5, 0.25, 0.05, 0.0}`
(hps1…hps7), MSE, lr 1.3e-4, otherwise the standard 8×64 curriculum. Outlet
daterange over-prediction ratio (pred max / true max 122.4) vs θ:

| θ | 1.0 | 0.95 | 0.75 | 0.5 | 0.25 | 0.05 | 0.0 |
|---|---|---|---|---|---|---|---|
| outlet ratio | **1.69** | 2.45 | 2.04 | 6.92 | **6.5e11** | 5.1e4 | 67 |

Monotone-ish degradation as θ drops (θ=0.25 blows up catastrophically). This
**confirms the design-note prediction**
([notes/mass_balance_stability_notes.md](notes/mass_balance_stability_notes.md)
§4): the fully-implicit term *is* the rollout governor; lowering θ reintroduces a
one-step feedback delay → CFL-like growth. **Conclusion: keep `mb_theta = 1`;
`mb_theta < 1` is NOT an inference-stability lever** (it is the opposite). The
`amp ≈ 12` q→h amplification is intrinsic and must be addressed by training-time
error correction (noise injection / detached rollout), not θ.

## h_loss_scale variants — `sava_small_v081_increment`, `*_mb_prior_increment`, `*_mb_no_prior_absolute`, `*_mb_exp_prior`

Compares how the h loss term is scaled/weighted (increment vs absolute, with/without
Q rating prior). Informed the `h_loss_weight = σ_h/(dt·σ_q)` choice.

## Hyperparameter search — `sava_small_v081_hpar_search_hps09`, `sava_v081_autotune`

LR-range test / autotune and hidden-dim / layer-count / mlp-depth search on the
small basin.

## Full-basin scale-up — `sava_full_v081` (slurm-246431)

Large run: 8 SparseConv layers, hidden 64, mlp 2, `enforce_mass_balance=true`,
`mb_theta=1.0`, 75,137 params; graph 8235 nodes / 11322 timesteps; 7918 train /
2262 val / 1132 test windows.

**Outcome — training divergence.** Single-step loss blew up around epoch 2
(~170 LR-backoff events fired). **Root cause:** heavy-tailed normalised targets
(extreme cells at hundreds of σ) amplified by the squared loss; larger basins
have heavier tails. *Not* the σ-ratio (identical across models), *not* LR step
size (peak LR only ~2e-7), *not* N-scaling (loss is a mean over nodes).
**Remedies** → variance-stabilising input transform + peak-weighted Huber loss;
tracked in [TODO.md](TODO.md) and [notes/peak_accuracy_todo.md](notes/peak_accuracy_todo.md).

## Smoke / regression runs — `test_run`, `test_run_full`, `test_sava_small(_v081)`, `test_sava_v081`

Small fixtures used for quick end-to-end validation of preprocessing, training,
rollout and postprocessing.