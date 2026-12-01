# Changelog

Interface changes that the S1TriangularHarness sees (`out.json` fields or meaning, `bbh-run` options,
seed names `bp:<SEED>`, exit codes, cost per step, `uv.lock`), from `f865897` (the first harness pin) on.
Each change has a "Harness impact" line. After the merge, the same content goes to a `handover` issue
in `yingjerkao/S1TriangularHarness` (CLAUDE.md, Git / GitHub).

## Unreleased: seeds, chirality, contract fixtures (branch `seeds-chirality`)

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
