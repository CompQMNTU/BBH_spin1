# Milestone notes

## M0 — Recon (done, PRs #3, #4)
See `docs/yastn_findings.md`. U1/U2 resolved, U3 partly (2×3 window runs; cost at target D open), U4 resolved with `bbh_tri.yastn_compat.exact_svd_backward`.

## M1 — Operators & lattice (2026-10-15)
Modules:
- `lattice.py`: bond vectors per class (`h`, `v`, `d`, `nnn_d`, `nnn_k1`, `nnn_k2`, plus third neighbors), |v|², sublattice map, geometry builder (`sqrt3`, infinite `patch`, finite `obc` — always `full_patch=True`), bond lists, square-NN paths.
- `operators.py`: S·S, (S·S)², h(J, K), quadrupole Q, spin vector, matrices in the canonical basis Sz = (+1, 0, −1).
- `hamiltonian.py`: `Model(theta, J2, K2, J_anis)` → couplings and bond Hamiltonians per class; E/site = sum of class means. J_anis (paper Sec. IV F) scales every bond between horizontal chains: `v`, `d` and, by our choice, all NNN classes; classes with zero coupling are dropped.

Design decisions:
- **Bonds are built by `lattice.bonds`, never `geometry.bonds()`.** Infinite lattice: one bond per unit-cell site and class, starting at the cell sites (`h`, `v` identical to YASTN's; `d` is YASTN's diagonal translated by (1, 0)). OBC: bonds leaving the patch are dropped, so no `Bond(None, …)`. ED and PEPS must both use this function (SPEC §3).
- **Paths:** `lattice.paths` returns all shortest square-NN paths in a fixed order (2 for `d` and `nnn_d`, 3 for the knight moves); `lattice.path(geo, bond, variant)` cycles through them so sweeps can alternate (SPEC §4.2). The 2×3 paths are exactly those verified against exact vectors in `tests/test_routing.py`.
- **U1:** built from Sz, S± (YASTN's U1 `Spin1` has no Sx, Sy). `quadrupole` returns only Q2 = (3Sz² − 2)/√3 and `spin_vector` only Sz for U1; the other components change Sz and vanish in U1 states (SPEC §2.2).
- **Basis:** U1 `to_numpy` orders Sz = (−1, 0, +1); `operators.as_matrix` permutes to (+1, 0, −1) so dense and U1 compare directly.

Tests: `tests/test_lattice.py`, `tests/test_operators.py` (dense and U1), `tests/test_hamiltonian.py`.

Open:
- `tests/yastn_utils.py` (M0 helpers) still has its own `diag_path` / `ss_yastn`; switch the M0 tests to `bbh_tri` when they are next touched.

## M2 — D = 1 product states (2026-10-15)
Modules:
- `states.py`: phase seeds (`FM`, `FQ`, `AFQ` with real |x>, |y>, |z> directors, `SU3` triad), mean-field E/site of a 3-sublattice product state (NN classes couple AB, BC, CA; NNN classes AA, BB, CC; all couplings incl. J_anis), `optimize_product_state` (L-BFGS over complex single-site states from the seeds plus random starts), `moment`, `product_peps` (vectors in the canonical basis; complex vectors need a complex config; U1 needs Sz eigenstates).
- `measure.py`: `ctm_env`, bond energy per class from rdms (`h` rdm1x2, `v` rdm2x1, `d` rdm2x2_anti_diagonal, `nnn_d` rdm2x2_diagonal) or, for the knight moves, `measure_nsite_exact` on the 12-term single-site expansion of J S·S + K (S·S)²; `energy` (E/site, per class); `order_parameters` (m, |Q| per site; U1 uses Sz, Q2 only).

Findings:
- rdm contraction: `tensordot(O, rdm, axes=((0,1,2,3),(1,0,3,2)))` / Tr; the other pairing fails the signature check. Verified against `measure_nn` with a non-Hermitian operator on a complex state (a real symmetric h cannot tell the orders apart).
- `rdm2x2_anti_diagonal(anchor)` returns legs (bottom-left, top-right) = our `d` bond order with anchor (x−1, y).
- `measure_nsite_exact` and `measure_2x2` accept U1 charged operators (S±).
- A class with no bonds on a finite patch (`nnn_k2` on 2 rows) is left out of `class_energies`.
- `measure.energy` weights each class mean by bonds per site (1 on the infinite lattice; len(bonds)/len(sites) on an OBC patch), so finite-patch E/site = total bond energy / sites.

Acceptance (SPEC §6 M2), `tests/test_product_states.py`:
- §3 table to 1e-10 (minimizer: ~1e-15); seed formulas E_FM, E_FQ, E_AFQ over θ; 120° coherent state = 2.254 at π/4.
- FQ optimal with E = 6 sin θ, m = 0 for 3π/2 < θ ≤ θ_c^MF; above it m grows continuously from 0 and E_opt − E_FQ scales as (θ − θ_c)² (ratio 4 within 20%); reduced AFM3 moments 0.47 / 0.78 / 0.95 / 0.99 at 1.66 / 1.7 / 1.8 / 1.9 π, E(1.7π) = −4.9576.
- Full pipeline (product PEPS → CTM χ = 1 → rdm / nsite) equals the mean-field energy to 1e-10 for every coupled class, including NNN and J_anis; U1 = dense for Sz-eigenstate seeds; |Q| through CTM; OBC patches.

Open:
- SPEC §5 lists an `m=2/3` product seed for `states.py`; its definition is not in SPEC, so it is not implemented.

## M3 — NN imaginary-time evolution (2026-10-16)
Modules:
- `gates.py`: up-triangle anchored at b = (x, y): a = b + (1, 0), c = b + (0, 1), bonds v = (b, a), h = (b, c), d = (a, c); every NN bond lies in exactly one up-triangle. exp(−τ h▲) is cut by two SVDs into a 3-site MPO along the square-NN path a → b → c and passed as `Gate(G=[G_a, G_b, G_c], sites=(a, b, c))` (legs ket, bra, virtual; left cut leg signature −1, as in `decompose_nn_gate`); `evolution_step_` then truncates both path bonds. On OBC patches, triangles cut by the boundary fall back to 2-site gates (`d` routed with `lattice.path`). `trotter2` = gates at τ/2 plus the reversed list. NNN gates: M5 (`nn_gates` raises for J₂, K₂ ≠ 0).
- `evolve.py`: second-order Trotter, τ = 0.1 → 0.05 → 0.02 → 0.01, truncation to D with EnvBP (default) or EnvNTU; each stage ends when the CTM energy (χ = D², fresh environment) changes by < 1e-7 between checks 20 steps apart, or after 400 steps. Site tensors are renormalized after every step.
- `states.random_product_peps`: independent random real state per site (dense).
- `scripts/m3_theta_scan.py` (resumable JSONL scan, state saving, warm start), `scripts/m3_plot_scan.py`.

Findings:
- **`evolution_step_` does not normalize the PEPS.** Tensor norms change by ~exp(−τE) per step and overflow/underflow to NaN after ~10³ steps (52 of 400 scan runs died with `array must not contain infs or NaNs` before the fix; θ = 1.5π grows ~1e5 per 20 steps). Once NaNs appear, `truncate_bipartite_` also raises `UnboundLocalError: pinv_c` (`_evolution.py:704`). Fix: `evolve.normalize_` after each step.
- **Unstable product seeds do not stay put.** The FM product state is an exact eigenstate of every gate, yet outside the FM phase round-off is amplified and the FM-seeded run reaches the same state as the others (often within 1e-8, so `best_per_theta` reports it under the `FM` label).
- **FM multiplet degeneracy:** from a random start in the FM phase, D = 2 converges to the exact FM energy with m = 0.74 (a superposition of FM directions). Seeded runs keep m = 1; the scan resolves ties in favor of the seeds.
- **χ = D² is not converged at the 1e-5 level.** At θ = π/2 every bond obeys (S·S)² ≥ 1, so E ≥ 3; the D = 4 scan state gives E = 2.9999942 at χ = 16 (h, v bonds 0.9999956 < 1), 3.0000107 at χ = 24 and 3.0000115 at χ = 36. Scan energies therefore carry ~2e-5 CTM error; enough for the phase diagram, but precise energies need χ ≥ 1.5 D² and the χ, 1.5χ check of SPEC §4.3.
- NTU (`which='NN'`, the cheapest) at D = 4: ~20 s per Trotter step vs ~0.3 s for BP, half in the bond metric (`_g_NN`), half in the truncation optimization; `initialization='SVD'` or smaller `max_iter` does not help. On the shared machine (load ~40) a step takes ~76 s. NTU warm start from the 80 BP winners (τ = 0.02, 0.01, `results/m3_scan_D4_NTU.jsonl`) is still running; the first finished point (θ = 0.525π, AFQ) agrees with BP to 8e-9. The NTU comparison follows in a separate commit.

Acceptance (SPEC §6 M3):
- (a) FM region: E = 3(cos θ + sin θ) to 1e-6 at θ = 0.6π, π, 1.2π from random starts at D = 2 (`tests/test_evolve.py`); in the D = 4 scan to ≲1e-9 over 0.525π–1.25π.
- (b) θ = 0, EnvBP, random start: E = −1.7878 (D = 2), −1.8102 (3), −1.8210 (4), −1.8298 (5), monotonically towards −1.8368(5) (D → ∞, paper) and below the D = 1 value −1.5; m = 0.89, 0.86, 0.84 (D = 2–4). D = 4 took 160 s, D = 5 1.6 h (single thread).
- (c) 80-point scan, D = 4, EnvBP, lowest energy of five starts (FM, FQ, AFQ, SU3 seeds, random), `docs/figures/m3_scan_D4.png`, data `results/m3_scan_D4.jsonl`: AFM3 0–0.225π (m 0.84 → 0.48), AFQ 0.25–0.475π (m = 0, |Q| up to 1.12), FM 0.5–1.25π (m = 1, |Q| = 1/√3), FQ 1.275–1.875π (m = 0), AFM3 from 1.9π (m = 0.84). Jumps in m and |Q| at π/4, π/2, 5π/4 and between 1.875π and 1.9π (paper: θ_c = 1.873(7)π). SPEC asks for D ≤ 6; only D = 4 is scanned so far (D = 5 takes ~1.6 h per point).

NTU follow-up (2026-10-18): the warm-start NTU scan drifted above EnvBP. In the FM phase the cause is the default `initialization="EAT_SVD"` of `truncate_`, which keeps metric-null components after path gates (docs/yastn_findings.md, NTU section); `evolve` now passes `initialization="EAT"` for NTU, and FM states stay exact over 400 steps. In the AFM3/AFQ phases NTU remains 1e-3 to 1e-2 above EnvBP at D = 4 with either initialization (at θ = 0.25π: EnvBP 1.67401, NTU from the BP state 1.68802 (unconverged when stopped), NTU from a product state 1.69106; the gap is open). The 42 partial NTU scan runs used the faulty setting and are not kept.

## M4 — Full update + AD (in progress, 2026-10-18)
AD part: `variational.py` (`Chain`: L-BFGS over raw site-tensor data, tensors normalized inside the loss, energy via `measure.class_energies` on torch tensors; checkpoint/resume; `validate` with the numpy backend at χ = D², 2D², 3D²; `pad`, `convert`), `scripts/m4_variational.py` (one chain, resumable), `tests/test_variational.py`. Design and deviations: docs/ad_workflow.md (**[impl]** marks).

Findings:
- At D = 3 the CTM projector SVDs keep an exactly degenerate pair (~2e-4 σ_max). `fp_ctmrg`'s implicit gradient was wrong by ×10 on one such state; the default is now plain backpropagation through the CTM sweeps (`ad="unrolled"`), with the pair's 0/0 term dropped (`exact_svd_backward(kept_degenerate="zero")`, small pairs only). AD = FD to 2e-8 there, but the dropped term has no a-priori bound, so `Chain` FD-checks the gradient after steps that zero a pair (docs/yastn_findings.md U4b).
- torch L-BFGS with `max_iter=1` allows no line-search zoom by default (`max_eval`); fixed in `Chain` (docs/ad_workflow.md §5b).

First result, θ = π/4, √3×√3, dense: D = 3 AD from the EnvBP state gives E = 1.67403 (validated, χ-converged), 0.0145 below EnvBP (1.68856); C₃ spread 1.8e-3. D = 2 stays at the BP minimum (1.84010).

Symmetry switch (SPEC §4.5): `operators.spin1(sym)` for sym in dense, U1, U1xU1, Z2xZ2. U1xU1 and Z2xZ2 use `operators.SymSpin1`, which builds every operator from its canonical-basis matrix (S± has no definite charge there) and keeps only charge-neutral order-parameter components (U1xU1: Sz, Q2; Z2xZ2: Q1, Q2). U1xU1 charges are (Sz, Sz²), the SU(3) Cartan subgroup, so only J = K bond Hamiltonians are accepted; Z2xZ2 uses the Cartesian basis |x⟩, |y⟩, |z⟩ with π-rotation parities. `states.to_dense` converts a symmetric PEPS for cross-checks; `scripts/m4_variational.py --sym ... --seed bp:NAME` seeds a symmetric chain by EnvBP from a compatible product state (symmetric tensors are not padded). Tests: `tests/test_symmetry.py` (D = 1 energies, D = 2–3 agreement with dense, AD gradient vs FD). At D = 2 dense breaks U1×U1 from the SU3 seed (docs/yastn_findings.md, Symmetric configs).

D = 4 at θ = π/4: the first chains (U1×U1 and dense, χ = 32) reached 1.6592 / 1.6614 and then stopped: a plain χ cut through a multiplet made CTM cycle (U1×U1) or split a near-degenerate pair (dense). Fixed with a multiplet- and gap-aware projector mask (`yastn_compat.gap_safe_truncation`, docs/yastn_findings.md); the chains were restarted from their last good states. Restarted U1×U1 chain (χ = 32, 300 steps, no failed steps, stopped at the step limit): validated E = 1.651264 (χ = 16), 1.650929 (32), **1.650875** (48), CTM converged at each χ, C₃ spread 1.4e-3; 0.0232 below D = 3 (1.67403), still above the paper's D = 12 value 1.632; the M4 acceptance is the D → ∞ extrapolation against 1.630(1) (SPEC §6). The last ~220 steps gained only 5e-5 (|g| ~1e-3), so the chain has plateaued rather than converged. The restarted dense chain stopped at step 80 (E_opt = 1.65588, not validated): from step 61 on the zero-mode gradient repeatedly failed the FD check (AD vs FD up to 5× apart at step 81, four retries), and `Chain` raised. Both restarts predate the single global cut of PR #10 (they ran the two-pass mask); whether the current mask removes the dense failure is untested.

**π/4 D ladder, U1×U1 (2026-10-24).** Validated energies at χ = 3D² (`results/m4/pi4_U1xU1_ladder.json`, states `results/m4/pi4_D{3..6}_U1xU1.pkl`):

| D | E (χ = 3D²) | chain |
|---|---|---|
| 3 | 1.6740320 | bp:SU3, χ_opt = 2D², converged |
| 4 | 1.6508645 | continued at 4D² from the stalled 3D² chain |
| 5 | 1.6438356 | bp:PATH from the D = 6 χ = 2D² chain, χ_opt = 4D²; 5e-3 below the bp:SU3 chain (1.6490700) |
| 6 | 1.6408868 | bp:PATH from that D = 5 state, χ_opt = 3D², stalled at step 172; 1.1e-3 below the first D = 6 chain (1.6419890) |

D = 6 at χ = 72 / 108 / 144: 1.6409678 / 1.6408868 / 1.6408902 (χ = 144 CTM not converged); C₃ spread 2e-3. D = 2 is left out: its CTM converges at no χ. Paper extrapolation (midpoint of lowest E and 1/D intercept): D 3–6 → 1.6226 ± 0.0183, D 4–6 → 1.6306 ± 0.0103, D 5–6 → 1.6335 ± 0.0074; every subset is consistent with 1.630(1), so the M4 π/4 acceptance holds, with an error bar 10× the paper's (D ≤ 6 here, D = 12 there). The estimate drifts towards 1.630 as small D are dropped: D = 3 lies outside the linear-in-1/D range.

At the stalled D = 6 state a line scan along −g (χ = 108, |g| = 2.5e-3) raises E by 9.6e-6 / 9.3e-6 / 9.2e-6 at t = 1e-4 / 3e-4 / 1e-3, then quadratically: a ~9e-6 loss jump, not curvature. The validated χ = 108 energy is 8.9e-6 above the optimizer's E₀, i.e. the chain sits on a low branch of the gap-safe χ cut that any step leaves. The jump is ~100× the 2D², D = 5 value (docs/ad_workflow.md §2); no gain is left along −g at this χ.

**θ = 0 D ladder, dense (dgxsa1h).** Validated: D = 2 −1.7929888, D = 3 −1.8199089, D = 4 −1.831611(1) (χ = 4D² chain on GPU, stopped at step 122 by CUDA OOM at step 123, already stalling; χ = 48 / 64 / 96 agree to 1.1e-6; m = 0.8034, |Q| = 0.301), D = 5 −1.834132(5) (χ = 50 / 75 / 100: −1.8341286 / −1.8341326 / −1.8341325; m = 0.7874 on all three sites, |Q| = 0.284). D = 5 chain: unrolled on CPU at χ = 75 for 191 steps (ended by a system-wide OOM kill), then `ad: fp` on GPU from that state, 165 steps at χ = 75 and 35 at χ = 74, both ended by a cut collision (docs/ad_workflow.md §3; validated there: −1.834066(1)). After the gap-safe fp cut (PR #24), a new fp chain at χ = 74 from that step-35 state ran 321 steps (|g| 2e-3 → 3.5e-4, −6.7e-5): it stalled at step 301, the final FD gate rejected the stall exit (one random direction off by orders of magnitude; jumps of the gap-safe cut inside the FD stencil suspected, issue #26), the chain resumed from a perturbed step-300 state, and it was stopped by hand at step 321 (6e-8 gained in 20 steps). D = 4 and D = 5 are therefore variational upper bounds; the remaining gain is not estimated. Extrapolation (`configs/extrapolate_theta0.yaml`): D 2–5 → −1.8497 ± 0.0156, D 3–5 → −1.8457 ± 0.0116, D 4–5 → −1.8392 ± 0.0050, all consistent with −1.8368(5) (with the step-35 D = 5 value: −1.8496 / −1.8456 / −1.8390). The states and logs are on dgxsa1h (`~/bbh_runs/theta0/`; D = 5: `t0_D5_fp74g.pt`, step 321, also `t0_D5_fp74g.step321.pkl`).

**FQ vs AFM3 at 1.86–1.89π, D = 5 (2026-11-07; 1.89π added 2026-11-11).** Both branches optimized by AD on √3×√3 at χ_opt = 3D², validated at χ = 50 / 75 / 100 (CTM converged at every χ; energies below at χ = 75). The χ series is converged to ~1e-5, not better. FQ: χ = 75 and 100 agree to ≤ 4.1e-6, but χ = 50 differs from χ = 75 by up to 4.5e-5 (1.86 / 1.87 / 1.88 / 1.89π: 1.8e-5 / 7e-7 / 1.6e-5 / 4.5e-5). AFM3 (χ series on dgxsa1h): the three χ agree to ≤ 4e-6, as reported by the dgxsa1h session.

- AFM3, dense, `ad: fp` on GPU (dgxsa1h, `~/bbh_runs/fq_afm3/afm3/afm3_t{θ}_D5n3.*`): seeded from the AFM3 D = 4 state at the same θ with noise 0.03 (with noise 1e-3 the 1.87π chain stayed at the D = 4 energy, −3.7477934, and stopped as converged after 6 steps). D = 4 states come from a cold chain 1.95π → 1.85π, each θ seeded from the previous one.
- FQ, U1, unrolled AD on CPU (lothlorien, run by a separate session; states and logs are there, not on dgxsa1h), χ = [75, 100], `max_sweeps` 50: seeded from the best D = 4 FQ state evolved at D = 5 (`bp:PATH`; 1.86π from the warm chain, 1.87π from cold_dn, 1.88π and 1.89π from cold). Peak memory 37 GB; resuming 1.89π from its step-155 checkpoint peaked at 76 GB (three earlier resumes under a 60 GB cap were OOM-killed within minutes).

| θ/π | AFM3 D = 4 | AFM3 D = 5 | FQ D = 4 | FQ D = 5 | AFM3 − FQ (D = 5) |
|---|---|---|---|---|---|
| 1.86 | −3.8961674 | −3.9067585 | −3.8865186 | −3.9002807 | −0.0065 |
| 1.87 | −3.7477933 | −3.7575831 | −3.7253386 | −3.7380466 | −0.0195 |
| 1.88 | −3.6007225 | −3.6088046 | −3.5607803 | −3.5763258 | −0.0325 |
| 1.89 | −3.4542666 | −3.4626282 | −3.3944159 | −3.4114336 | −0.0512 |

FQ D = 4 at χ = 48; at 1.86π from the warm chain (χ = 32 / 48 / 64: −3.8864621 / −3.8865186 / −3.8864964, |Q| 0.604, C₃ spread 0.003), at 1.87–1.89π from the cold chains. AFM3 D = 4 at 1.89π (χ = 32 / 48 / 64: −3.4542649 / −3.4542666 / −3.4542658) stalled at step 94 with \|g\| = 8.4e-4; m 0.726, |Q| 0.366, C₃ spread 0.0024.

| θ/π | branch | stop, last \|g\| | h / v / d | m | \|Q\| | C₃ spread |
|---|---|---|---|---|---|---|
| 1.86 | AFM3 | max_steps 300, 5.7e-3 | −1.30429 / −1.30378 / −1.29869 | 0.509 | 0.460 | 0.006 |
| 1.86 | FQ | max_steps 300, 3.2e-3 | −1.30474 / −1.30519 / −1.29035 | ≤ 1.5e-4 | 0.557 | 0.015 |
| 1.87 | AFM3 | max_steps 300, 2.0e-3 | −1.25329 / −1.25323 / −1.25106 | 0.609 | 0.401 | 0.002 |
| 1.87 | FQ | stalled (125 steps at χ = 75, 9 at 100), 1.9e-3 | −1.24923 / −1.24923 / −1.23959 | ≤ 1.5e-4 | 0.536 | 0.010 |
| 1.88 | AFM3 | max_steps 300, 5.4e-3 | −1.20361 / −1.20459 / −1.20061 | 0.666 | 0.368 | 0.004 |
| 1.88 | FQ | max_steps 300, 3.4e-3 | −1.19914 / −1.19914 / −1.17805 | ≤ 1.5e-4 | 0.511 | 0.021 |
| 1.89 | AFM3 | max_steps 300, 7.0e-3 | −1.15473 / −1.15549 / −1.15241 | 0.696 | 0.338 | 0.003 |
| 1.89 | FQ | max_steps 300, 4.9e-3 | −1.14581 / −1.14554 / −1.12008 | ≤ 8.4e-5 | 0.484 | 0.026 |

At equal D = 5, AFM3 is lower at all four θ, and the gap grows by 0.013–0.019 per 0.01π. On the AFM3 side, m and |Q| depend smoothly on θ, with m shrinking by 0.03–0.06 from D = 4 to 5. The FQ states have m = 0 but are anisotropic: the d bonds lie 0.010–0.026 above h and v (AFM3: 0.002–0.005). FQ gains more per D than AFM3 (D = 4 → 5: 0.0138 / 0.0127 / 0.0155 / 0.0170 vs 0.0106 / 0.0098 / 0.0081 / 0.0084 at 1.86 / 1.87 / 1.88 / 1.89π), so the equal-D gap shrinks towards D → ∞. Extrapolation with the paper's 1/D method (midpoint of lowest E and 1/D intercept; FQ D = 3 validated at χ = 2D²):

| θ/π | FQ D 4–5 | FQ D 3–5 | AFM3 D 4–5 | AFM3 − FQ (D 4–5 / FQ D 3–5) |
|---|---|---|---|---|
| 1.86 | −3.9278 ± 0.0275 | −3.9284 ± 0.0281 | −3.9279 ± 0.0212 | −0.0001 / +0.0004 |
| 1.87 | −3.7635 ± 0.0254 | −3.7673 ± 0.0292 | −3.7772 ± 0.0196 | −0.0137 / −0.0099 |
| 1.88 | −3.6074 ± 0.0311 | −3.6081 ± 0.0318 | −3.6250 ± 0.0162 | −0.0176 / −0.0168 |
| 1.89 | −3.4455 ± 0.0340 | −3.4455 ± 0.0340 | −3.4794 ± 0.0167 | −0.0339 / −0.0339 |

The central estimates cross at ≈ 1.86π, ~0.013π below the paper's θ_c = 1.873(7)π (SPEC §3, full update, FQ to D = 11, AFM3 to D = 9). The difference is not significant: each extrapolated energy carries an error of 0.016–0.034, at least as large as every difference in the table, and the difference changes by only ~0.9 per unit θ/π between 1.86π and 1.88π (~1.4 between 1.86π and 1.87π), so the energy errors translate into ±0.02–0.03π in θ_c. The FQ D = 4 and 5 states at 1.86π descend from the warm chain, which at 1.87π lay ~1e-3 above the cold one; FQ at 1.86π is probably ~1e-3 too high, which moves θ_c slightly down, well inside the error. The data are consistent with the paper. Further caveats: every chain stopped with \|g\| ~ 2–7e-3 (the AFM3 chains at the step limit), so all energies are upper bounds with unestimated remaining gain; AFM3 has no D = 3 point in the fit; two-point (D 4–5) extrapolations have no internal check of linearity in 1/D. At 1.85π the cold AFM3 D = 4 chain lost its moment (m = 0.037, |Q| = 0.602, E = −4.0482718), so the AFM3 branch ends between 1.85π and 1.86π at D = 4. The D = 4 BP scan (M3) found FQ best up to 1.875π (E = −3.6253724 there), but AD AFM3 at D = 4 is lower at both 1.87π and 1.88π; the BP scan's AFM3 starts were poor here. At 1.89π (FQ D 3 / 4 / 5 = −3.3660582 / −3.3944159 / −3.4114336) AFM3 is lower by 0.034, twice AFM3's error bar (0.017) but equal to FQ's (0.034), so this point too is not significant on its own; the difference changes by ~1.6 per unit θ/π between 1.88π and 1.89π, consistent with a crossing near 1.86π.

Open (SPEC §6 M4): EnvCTM full update (blocked upstream with 3-site gates, docs/yastn_findings.md); continue θ = 0 D = 5 with the gap-safe fp cut (issue #22 fixed; docs/ad_workflow.md §3); FQ/AFM3 at 1.86–1.88π: D ≥ 6 to shrink the extrapolation errors (θ_c ≈ 1.86π, not significant), an AFM3 D = 3 point, and points below 1.86π to bracket the crossing; gradient gate near θ ≈ 1.87π; profiling at D ≥ 4 (unrolled memory).

## M5 — NNN extension (2026-10-27, issue #19)

- **Gates** (`gates.py`): `nnn_gates` builds one 2-site gate exp(−τh) per NNN bond, routed along `lattice.path(geo, bond, variant)` with identities on the inner sites; `model_gates` = NN triangles + NNN gates. `evolve` uses it and alternates the path variant per Trotter step (6 lists per τ, covering 2 'nnn_d' and 3 knight paths), with energy checks after whole cycles (`path_variant` fixes one). Second order: list at τ/2 + reverse, as for NN.
- **Cells:** a gate path must visit each unit-cell tensor once (`lattice.gate_paths`); yastn applies other paths silently and wrongly (`docs/yastn_findings.md` U1b). On √3×√3 every NNN pair shares a tensor, so NNN gates raise there. (3, 3) and (6, 6) have every path, (2, 2) one path per knight class. Measurement and AD work on any cell, √3×√3 included.
- **Acceptance (SPEC §6 M5):**
  - (a) one untruncated first-order sweep with all classes equals the exact gate sequence on 2×3 and 3×2 OBC patches, for 3 path variants (`test_gates.py`); single path gates against ED as before (`test_routing.py`); the CTM energy of an entangled NNN-evolved D = 3 state on those patches equals the exact ⟨H⟩ to 1e-10 (`test_nnn.py`). A 3×3 patch is out of reach without truncation (13–20 GB arrays).
  - (b) D = 1 with J₂, K₂: the optimized product state's CTM energy equals the minimizer's to 1e-10 on √3×√3 (`test_product_states.py`), (3, 3) and (6, 6); uniform seeds on (2, 2).
  - (c) θ = 0, J₂ = 0.1, D = 2, (3, 3), τ = 0.1 then 0.05: path 0 −1.53833, path 1 −1.53839, alternating −1.53794 (spread 4e-4; truncation error per step ~5e-2). Test bound 1e-3.
- **AD:** gradients through all NNN classes, including the knight windows, match FD with unrolled AD on √3×√3, (2, 2), (3, 3) and with fp on √3×√3. Two yastn problems turned up on patch cells: `fp_ctmrg` lost the cell geometry in a `to_dict` round trip (fixed in `yastn_compat` for every `TriangularLattice.to_dict`), and its gradient is still wrong by O(1) there, also for the NN model, so `Chain` refuses `ad="fp"` on patch cells (U4d). Production `fp` runs so far were all √3×√3.
- **Cost (U3):** the knight windows dominate: D = 4, χ = 48: AD evaluation 60 s and 37 GB with NNN vs 8 s and 2.4 GB without; D = 5 numpy: 61–73 s per knight class vs 7 s for the CTM. Each knight bond is 12 window contractions; one rdm per window would be ~12× cheaper (open).
- **Runs:** `J2`, `K2` options in the variational, validate, seed, line_scan and scan tasks; records carry them, a checkpoint resumes only with the same couplings (`Chain` meta), and `extrapolate` refuses to mix them. `scan` takes `cell`/`cell_dims`. Scripts: `--J2`, `--K2`, `--cell`, `--cell-dims`.

Open: NTU with NNN gates (untested); full update with EnvCTM does not run with our 3-site gates (docs/yastn_findings.md, full update); the knight-window rdm (cost); `fp` on patch cells (upstream); M6 cuts.

## M6 prep — stripe and tetrahedral seeds, scalar chirality, J_chi (2026-12-01)

- **Seeds** (`states.FOUR_SUBLATTICE`, map 2(r%2)+(c%2)): `STRIPE` = `STRIPE_H`, `STRIPE_V`, `STRIPE_D` (collinear |+1⟩/|−1⟩; one NN class ferro), `TETRA` (coherent states along the tetrahedron directions, complex128). `product_peps` refuses a cell that does not hold the pattern. STRIPE_H: even rows; STRIPE_V: even columns; STRIPE_D, TETRA: both even, e.g. (2, 2). Patch cells: `ad: unrolled` only.
- **Chirality** (SPEC §2.2): `measure.chirality`, out.json `validation.chirality`. Six Sz-conserving terms in the spherical basis, so dense and U1 work. A real state in the (+1, 0, −1) basis has χ = 0; chiral states must be complex.
- **J_chi** (SPEC §4.2): up-triangle gate gets +J_chi χ, a separate gate per down triangle (path order clockwise, so −J_chi). Energy and AD loss add 'tri_up', 'tri_down'.
- **Contract fixtures** for the harness: `tests/data/contract/`, `tests/test_contract.py`, CHANGELOG.md.

Check runs (configs/check_seeds.yaml, check_jchi.yaml; Nano5 H100, dense; E = validated E/site at the largest χ):

| Point | Seed (cell) | D | E | m | \|Q\| | χ_△ |
|---|---|---|---|---|---|---|
| A: θ = 0, J₂ = 0.3 | STRIPE (2,2) | 2 / 3 | −1.639675 / −1.648207 | 0.85 / 0.84 | 0.35 / 0.34 | 0 |
| A | AFM3_120 (√3) | 2, 3 | CTM fails; D = 2 reached −1.152 before | | | |
| B: θ = 0.1476π, J₂ = 0.268 | TETRA (2,2) | 2 / 3 | 0.561226 / 0.502984 (interim) | 0.89 / 0.84 | 0.43 / 0.39 | +0.84 / +0.74 |
| B | STRIPE (2,2) | 3 | 0.532505 | 0.80 | 0.41 | 0 |
| B | AFM3 (√3) | 3 | 0.681607 | 0.01 | 0.01 | 0 |
| C: θ = 0.194π, J₂ = 0.082 | AFM3 (√3) | 2 / 3 | 1.260763 / 1.117115 | 0.67 / 0.45 (0.05–0.65) | 0.43 / 0.44 | 0 |
| C | AFQ (√3) | 2 / 3 | 1.260807 / 1.117113 | 0.67 / 0.44 (0.03–0.65) | 0.43 / 0.44 | 0 |
| C | TETRA (2,2) | 2 / 3 | 1.310778 / 1.216238 | 0.76 / 0.68 | 0.42 / 0.32 | 0 / +0.39 |
| C | J_chi = −0.2 → warm J_chi = 0 (√3) | 2 / 3 | 1.283677 / 1.117112 | 0.73 / 0.44 | 0.46 / 0.44 | 0 |

- A: the stripe is far below the 120° state, which is unstable on √3 at this J₂ (classical threshold J₂ = 1/8).
- B: the tetrahedral state is lowest and keeps χ ≈ 0.74 at D = 3 (product state 4/(3√3) ≈ 0.770).
- C: AFM3, AFQ and the J_chi = −0.2 warm start reach the same state at D = 3 (spread 3e-6): one sublattice with m ≈ 0.03–0.05, two with m ≈ 0.65; no chirality. TETRA keeps χ ≈ 0.39 at D = 3 but lies 0.099 higher (metastable). Most chains stopped at the 150-step cap (|g| ~ 1e-3–7e-3): upper bounds.
- J_chi: −0.2 gives χ ≈ 0.03–0.07 and the warm start loses it. −1.0 gives χ ≈ 0.44 (D = 2) and 0.48 (D = 3), but both chains end on a CTM failure after ~25 steps (100 sweeps not enough); the warm starts from their checkpoints (check_jchi entries 5, 7) are open.
- Cost, (2, 2) cell: D = 2: 0.2 GB GPU, ~4 s per step; D = 3 (χ = 27): 4–5 GB, 7–9 s; D = 4 (χ = 48): 23.7 GB, 9.3 s per evaluation, 17 CTM sweeps (~1.4 GB per stored sweep). Scaling ~D⁸ at χ = 3D² gives ~140 GB at D = 5: unrolled AD on (2, 2) stops at D = 4 on an 80 GB GPU (fp is refused on patch cells). The BP seed on (2, 2) with NNN gates takes > 1 h per τ at D = 3–4.
- `Chain` aborts the run after 4 CTM retries in one step, with no validation; chiral and frustrated states hit this at D = 2–3 within 50–100 sweeps.

Open: J_chi = −1.0 warm starts; CTM robustness for chiral states (a graceful stop with validation instead of an abort); `validation.correlations`, which the harness reads but this code does not write.

## M6 prep — complex seeds at J_chi = 0 (2026-12-01)

- `complex: true` (variational, seed): complex128 tensors plus complex Gaussian noise (relative size
  `noise`) on every entry. Reason: at J_chi = 0 the energy is even under complex conjugation, so the
  gradient at a real state has no imaginary part (test `test_real_start_has_no_imaginary_gradient_at_j_chi_0`)
  and a real seed stays real. Works on sqrt3 (`unrolled`, `fp`) and patch cells (`unrolled`); FD checks
  pass for fp on sqrt3 and unrolled on (2, 2) at J_chi = 0.
- fp from a near-product start (noise 1e-3 on a product seed) fails, real or complex: the CTM keeps
  an environment of dimension 1 and `fp_ctmrg`'s gauge fixing calls ARPACK on a 1x1 operator. Use a
  `bp:` seed, a saved state or larger `noise`.
- Checks (`configs/check_complex.yaml`, dense, D = 2, validated at chi = 8, 12; Nano5 jobs 511235,
  511236; most chains end at the 100-step cap):

  | Point | Seed (cell) | E (chi 12) | mean χ | mean \|χ\| |
  |---|---|---|---|---|
  | θ = 0, J₂ = 0 | AFM3_120 + complex (√3) | −1.7929886 | −2.8e−6 | 7.2e−6 |
  | θ = 0, J₂ = 0 | random + complex (√3) | −1.7929873 | −9.1e−7 | 3.3e−5 |
  | θ = 0, J₂ = 0.3 | STRIPE + complex (2, 2) | −1.6159771 | +2.1e−5 | 6.7e−5 |
  | θ = 0.194π, J₂ = 0.082 | AFM3 + complex (√3) | 1.2615226 | +6.0e−4 | 8.7e−4 |
  | θ = 0.194π, J₂ = 0.082 | random + complex (√3) | 1.2616517 | −2.8e−5 | 3.4e−4 |
  | θ = 0.194π, J₂ = 0.082 | random + complex (2, 2) | 1.3107777 | +8.6e−5 | 8.6e−5 |
  | same, J_chi = −1.0, 20 steps | AFM3 (√3) | 0.9546409 (incl. J_chi term) | +0.339 | 0.339 |
  | same, J_chi = 0 warm start | the state above | 1.2836983 | −2.9e−5 | 1.2e−3 |

- Cost, complex vs real, same state and chi (H100, D = 3, chi = 27, 15 steps from optimized D = 3 states,
  job 511291): sqrt3 0.459 → 0.488 s per CTM sweep (×1.06), GPU peak 1.26 → 2.45 GB (×1.9); (2, 2)
  0.782 → 0.823 s per sweep (×1.05), 5.51 → 11.11 GB (×2.0). Larger D not measured; complex128 doubles
  the bytes per entry, so budget ×2 memory.

## Production layer (2026-10-23)
Modules: `io.py` (state pickles; a `Chain` checkpoint loads as a state; atomic JSON; `metadata()` = git hash and dirty flag, bbh-tri/yastn/torch/numpy/python versions, host, time, threads, recorded in every result), `extrapolate.py` (paper method; `subsets` over consecutive D), `scan.py` (the M3 θ scan, moved from the script), `runs.py` (tasks: variational, validate, seed, line_scan, extrapolate, scan; option dicts checked against defaults, unknown keys raise), `cli.py` (`bbh-run CONFIG.yaml`, `runs:` batches with `--index` for job arrays, `{name}` templating, `--set`, `--dry-run`). `configs/` holds examples, `scripts/slurm/` a SLURM array template (not run: no cluster here) and `local_run.sh` (systemd memory cap, detached). `scripts/m3_theta_scan.py` and `scripts/m4_variational.py` keep their flags as wrappers, so existing runs resume unchanged.

Design decisions:
- **Stall exit.** `Chain.run` returns 'stalled' when the last 5 steps used ≥ 25 loss evaluations and gained < 2e-8 per evaluation. On the D = 4–6 π/4 histories this flags the stalls (D = 6 χ = 108: 21/21/18 evaluations for 6e-8, 1e-9, 3e-10; D = 4 χ = 48; D = 5 from the D = 6 seed, which even rose by up to 5e-7 on some steps) and leaves cheap slow tails alone (D = 5 χ = 100 and D = 4 χ = 64: 1 evaluation per step for ~1e-7).
- **χ stages.** `chi: [3D2, 4D2]` continues a stalled stage at the next χ from its last state (stage k > 0 checkpoints to OUT.chiN.pt; finished stages in OUT.stages.json). A stage that hit `max_steps` is resumed on the next run, so raising `max_steps` continues it as before.
- **Clean stop.** `max_hours` ends the run with status 'time' before a batch limit; rerunning resumes. The optimization stops `validate_reserve_hours` (default 0) early; validation runs one χ at a time and stops at `max_hours`. An incomplete validation goes to `validation_partial`, which `extrapolate` does not read. A run cut at the optimization cutoff validates its current state in the reserve as `validation_interim` (also not read by `extrapolate`). A single χ cannot be interrupted, so the reserve must cover the largest. An evolving seed (`bp`, `bp:NAME`, `bp:PATH`) also stops at the cutoff: its state goes to `OUT.seed.pkl` (progress in `OUT.seed.pkl.json`, tagged with the init options, D, θ and sym), and the next run continues it at the unfinished τ; other options start it afresh.
- **Provenance.** OUT.run.json holds the initialization options (seed, noise, rng, schedule, cell, cell_dims) and one record per session (`io.metadata()` and the resolved options; each stage names the session that ended it), so a chain resumed across code revisions records all of them (copied into OUT.json as `init`, `sessions`). Resuming with other initialization options raises. A chain from before this file gets the options of the first run that finds it, marked `unverified`, and later runs are held to them. The `seed` task writes OUT.json beside the state (options, metadata, and the record of the state it was evolved from: a seed sidecar, or OUT.json of a variational run without its history); a variational record copies it as `seed_provenance`.
- **Seeds.** `bp:PATH` evolves a saved state at D with EnvBP (grows or truncates bonds): the D = 5 reseed from the D = 6 state, 5e-3 below the bp:SU3 chain, used it (scratch script before).

Open: HDF5 output (SPEC §5 asks for HDF5/JSON; results are JSON + pickles); `bbh-hysteresis` (needs the FQ/AFM3 study); the SLURM template is untested.

## M6 — Physics scans (in progress, 2026-11-19)

**Observables** (`measure.py`, `tests/test_correlations.py`), the measurement side of the J₂ cuts (SPEC §4.3, §6):
- `ordered_moments`: m(q), Q(q) at Γ, K, M1–M3 from the one-site expectations, F_X(q) = (1/N) Σ_s e^{−iq·r_s}⟨X_s⟩, with K' folded into K (weight 2). Normalized so that 120° gives m(K) = m, a stripe m(M_i) = m, tetrahedral order m(M_i) = m/√3 each, FQ Q(Γ) = |Q|, AFQ Q(K) = |Q|. Momenta are (q_row, q_col) in units of 2π (`MOMENTA`). Only momenta commensurate with the cell are reported (sqrt3: Γ, K; (2, 2): Γ, M; (6, 6): all), and requesting another raises. Tests: product-state values and Parseval over complete momentum sets.
- `correlations`: ⟨S₀·S_r⟩ and ⟨Q₀·Q_r⟩ (Q·Q = 2(S·S)² + S·S − 8/3), optionally connected, along a1 ('h') or a2 ('v'), r = 1..rmax, by exact line contraction (`EnvCTM.measure_line`). Checked against the bond rdms at r = 1, an exact 1×3 window at r = 2, and factorization on product states. The cost grows like rmax² per start site (each r is a new contraction). Correlations along a1 − a2 are not implemented.
- `chiralities`: ⟨S₁·(S₂×S₃)⟩ on the up and down triangle of each cell site, counterclockwise for a1 = (1, 0), a2 = (1/2, √3/2), via `measure_2x2`. Checked on the tetrahedral product state (4/(3√3)) and on an NN-evolved complex D = 2 state against the ε_abc expansion through `measure_nsite_exact`. A real PEPS in the Sz basis gives exactly 0, so a chiral state needs a complex config.
- `correlation_lengths`: ξ_j = −L/ln|λ_j/λ₀| from the CTM transfer-matrix spectrum (numpy only; `charge` selects the sector in symmetric configs). At D = 3 (θ = 0.2π, χ = 12) the connected S and Q correlations decay faster than ξ₁: the leading mode does not couple to them; the test checks only ξ_eff ≤ ξ₁.
- Symmetric configs: U1 uses the S± expansion. U1×U1 and Z2×Z2 expand S·S, (S·S)² and the triple product into config-basis transition operators (`operators.matrix_terms`), which costs several times more contractions. All three agree with their dense copies to 1e-11.

The test states have small χ because a plain χ cut does not converge there: the D = 3 test state at χ = 18 runs 200 sweeps to max_dsv 1e-7, while χ = 12 converges. Use `gap_safe_truncation` in production measurements.

**In validation records** (2026-11-21): `variational.validate(..., observables=True, corr_rmax=r)` adds `"observables"` at the largest χ (`measure.observables`: m(q), Q(q), chirality per triangle, ξ along a1 and a2, connected S·S and Q·Q to r along both directions from every cell site). The `validate` and `variational` tasks do this by default (`observables: true`, `corr_rmax: 6`; `corr_rmax: 0` skips the correlations); the variational task measures them only in its last-χ validation call. `correlation_lengths` returns fewer (or no) lengths when the transfer matrix is too small for ARPACK (D = 1). Cost at dense D = 5, χ = 75 on √3×√3 (AFM3 1.86π state; one thread, shared node): CTM 24 min (already part of the validation), m(q)/Q(q) 8 s, chirality 77 s, ξ along a1 10 s, one line contraction 0.6 s + 0.3 s per site, correlations to r = 4 from one site in one direction 72 s, so ≈ 12 min for the default r = 6 (3 sites, 2 directions); U1×U1 and Z2×Z2 need several times more contractions. On that state m(K) = 0.509, as in the FQ/AFM3 table, and ξ_h = 1.17.

Open: a one-sweep correlation variant that reuses the left environment (linear in rmax); full S(q) from window sums; ⟨S·S⟩ along a1 − a2.
