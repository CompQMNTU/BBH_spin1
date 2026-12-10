# Changelog

Interface changes that the S1TriangularHarness sees (`out.json` fields or meaning, `bbh-run` options,
seed names `bp:<SEED>`, exit codes, cost per step, `uv.lock`), from `f865897` (the first harness pin) on.
Each change has a "Harness impact" line. After the merge, the same content goes to a `handover` issue
in `yingjerkao/S1TriangularHarness` (CLAUDE.md, Git / GitHub).

## Unreleased: truncated AD backward (branch `ad-tail-unroll`, on top of `sqrt3-nnn-start`)

- **New option** `ad_tail` (default null) for `variational` with `ad: unrolled`: the CTM converges without
  the autograd graph, then the gradient is backpropagated through `ad_tail` more sweeps from the converged
  environment only. GPU memory then scales with `ad_tail`, not with the sweeps the CTM needs (unrolled
  AD stores every sweep: complex (2, 2) D = 4 stripe starts need 25–62 sweeps per evaluation, ~2 GB each,
  which fits no GPU, jobs 513250, 516696, 520626). The loss is unchanged; the gradient drops a term
  ~ρ^k (ρ: CTM contraction rate per sweep), so `step()` FD-checks it on the first step and every
  `fd_check_every` steps (as for zeroed degenerate pairs). `max_sweeps` then caps only the graph-free
  sweeps. Not part of the checkpoint meta: a run resumes with or without it (a resume with another
  `ad_tail` starts a fresh L-BFGS history and FD-checks the next step).
  - Harness impact: new key `options.ad_tail` in every out.json; set it for (2, 2) at D = 4 (cost table
    in the handover); `ad_tail` with `ad: fp` or < 1 raises ValueError.

## Unreleased: √3 start at J₂ ≠ 0 (branch `sqrt3-nnn-start`)

- **Changed behaviour (was an error):** `bp`, `bp:<SEED>` and `bp:PATH` on a cell without NNN gate paths
  (√3×√3) with J₂ or K₂ ≠ 0 now run the BP start with the NN terms (and J_chi) only; the chain then
  optimizes the full H. Before, they raised "no square-NN path". Runs that worked before do not change.
  Works with `ad: fp` and `complex: true` (checked for AFM3_120, FQ, AFQ).
  - Harness impact: seed `bp:<NAME>` with `cell: sqrt3`, `ad: fp`, J₂ ≠ 0 now works; no new seed form or
    key. New key `init.bp_gates` (str, `"nn"`) in `out.json` (and OUT.run.json) only for such runs.
- **New option** `bp_gates` (default null) for `variational` and `seed`: `"nn"` runs the BP start with
  the NN terms only on every cell (e.g. (2, 2), where the BP start with NNN gates takes > 1 h per τ at
  D = 3); the chain then optimizes the full H. Records `init.bp_gates = "nn"`.
  - Harness impact: new key `options.bp_gates` in every out.json; set `bp_gates: nn` for `bp:<NAME>` on
    (2, 2) at J₂ ≠ 0 to keep the seed short.
- **New option** `window_checkpoint` (default false) for `variational`: recomputes the knight-bond windows
  in the backward pass instead of storing them. Same loss and gradient; less GPU memory, more time.
  - Harness impact: new key `options.window_checkpoint`; needed for (2, 2) at D = 4, K ≠ 0 (cost table in
    the handover). Every (2, 2) D = 4 run at θ = 0.194π, J₂ = 0.2 without it ran out of 80 GB (job 512854).
- **Changed cost (same values):** knight bonds at K ≠ 0 use 8 window contractions instead of 12
  (`measure.window_terms`; identity Q·Q = 4(S·S)² + 2 S·S − 16/3 for Q_ab = S_aS_b + S_bS_a − (4/3)δ_ab). Energies agree to roundoff (1e-12).
  - Harness impact: lower time and memory per step at J₂ ≠ 0, K ≠ 0; no field changes.
- The step log line shows `chi_eff` (largest CTM corner dimension); log only, not in out.json.
- **Contract fixture** `tests/data/contract/sqrt3_fp_nnn/out.json` (√3, fp, J₂ = 0.2, bp:AFQ, `complex: true`).
  - Harness impact: one more case for `s1h pin check ipeps`; shows `init.bp_gates` and NNN classes on √3.
- New configs `configs/cut2_cost.yaml` (cost at χ = 3D², 4D²) and `configs/cut2_check.yaml` (cut-2 checks).

## PR #38 (`9101031`): complex seeds at J_chi = 0

- **New option** `complex` (default false) for the `variational` and `seed` tasks (`--set complex=true`
  or `complex: true` in the YAML). Any seed (product name, `random`, `bp`, `bp:<SEED>`, saved state)
  becomes complex128, and every tensor entry gets complex noise of relative size `noise` (default 1e-3).
  Works on every cell and AD mode (sqrt3 with `unrolled` or `fp`; patch cells with `unrolled`).
  Default false: real seeds stay real, results unchanged.
  - Harness impact: new key `options.complex` (bool) in every `variational` out.json. `init.complex`
    (in OUT.run.json) only when true. A complex run has non-zero `validation.chirality` in general;
    no other field changes. A chain started real cannot resume as complex (or back): use another out.
  - Cost (harness budget rows): complex vs real at D = 3, chi = 27 (H100): ×1.05 time per CTM sweep,
    ×2 GPU memory, on sqrt3 and (2, 2) (docs/milestones.md). Larger D not measured; budget ×2 memory.
- **Contract fixture** `tests/data/contract/complex_seed/out.json` (sqrt3, unrolled, AFM3_120 +
  `complex: true`, J_chi = 0). All fixtures regenerated (`options.complex`).
  - Harness impact: one more case for `s1h pin check ipeps`.

## PR #37 (`2e1fd2f`): seeds, chirality, contract fixtures

- **New seeds** `STRIPE` (= `STRIPE_H`), `STRIPE_H`, `STRIPE_V`, `STRIPE_D` (collinear |+1⟩/|−1⟩
  stripes) and `TETRA` (4 coherent states along the tetrahedron directions; complex128). They use the
  4-sublattice map 2(r%2)+(c%2). Cells: `STRIPE_H` needs an even number of rows, `STRIPE_V` an even
  number of columns, `STRIPE_D` and `TETRA` both even, e.g. `cell: patch, cell_dims: [2, 2]`. Other
  cells raise ("this seed pattern does not fit the unit cell"). Patch cells need `ad: unrolled`.
  - Harness impact: new seed names `bp:STRIPE`, `bp:STRIPE_H`, `bp:STRIPE_V`, `bp:STRIPE_D`,
    `bp:TETRA` (also without `bp:`: plain product seed padded to D). On √3×√3 with J₂ ≠ 0 a `bp:`
    seed raises (NNN gates need a patch cell): use the plain name there (e.g. `AFM3_120`).
- **New field** `validation.chirality` (also in `validation_interim`): `{"up": {"(r, c)": float},
  "down": {"(r, c)": float}, "mean_up", "mean_down", "mean", "mean_abs": float, "convention": str}`,
  one up and one down triangle per unit-cell site, χ = ⟨S_i·(S_j×S_k)⟩ counterclockwise (SPEC §2.2).
  `null` for U1xU1 and Z2xZ2 states.
  - Harness impact: optional new field; no existing field changes.
- **New option** `J_chi` (default 0): H += J_chi Σ_△ χ_△. Only when J_chi ≠ 0: top-level `J_chi`,
  class energies `tri_up` and `tri_down` in `validation.class_energies[chi]` and `history[].class_energies`
  (J_chi × mean chirality per triangle kind; part of E). `options.J_chi` (and `sessions[].options.J_chi`)
  is always present now (0.0). `scan` rejects J_chi ≠ 0. `extrapolate` refuses to mix J_chi values and writes
  `model.J_chi` only when it is nonzero.
  - Harness impact: E = h+v+d+NNN classes no longer holds when J_chi ≠ 0 (add `tri_up`, `tri_down`);
    the harness runs J_chi = 0 only, so nothing changes there.
- **New field** `history[].gpu_peak_gb` (CUDA runs only): peak GPU memory of that step.
  - Harness impact: optional; for budgets.
- **Contract fixtures** `tests/data/contract/{sqrt3_fp,p22_unrolled,max_steps}/out.json`, written by
  `runs.run_variational`; `tests/test_contract.py` checks them against the code;
  regenerate with `scripts/make_contract_fixtures.py`.
  - Harness impact: `s1h pin check ipeps` can read them.
- `uv.lock`: unchanged.

## PR #36 (`981cc18`, merged before this branch): M6 observables in `validate`

- **New field** `validation.observables` (also in `validation_interim`, and top-level `observables` in
  the `validate` task), at the largest validated chi only: `{"chi": int, "ordered_moments": {q: [m(q), Q(q)]},
  "chirality": {"up" | "down": {"(r, c)": float}}, "correlations": {"h" | "v": {"SS" | "QQ": {"(r, c)":
  [C(r), r = 1..corr_rmax]}}}, "correlation_lengths": {"h" | "v": [xi, ...]}}`. Connected correlations
  along a1 ("h") and a2 ("v"). New options `observables` (default true) and `corr_rmax` (default 6;
  0 drops "correlations"). Its chirality uses the same triangles and orientation as
  `validation.chirality`, and also covers U1xU1/Z2xZ2.
  - Harness impact: optional new field. It is not `validation.correlations` (which the collector reads as
    `{"1": ..., "sqrt3": ...}` and which the code does not write): `observables.correlations.h.SS[site][0]`
    is the NN (r = 1) S·S; there is no √3-distance value. Validation takes longer (correlations to r = 6).
- `pyproject.toml`: comment only (cu126 index); `uv.lock` unchanged.
