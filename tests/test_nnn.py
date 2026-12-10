"""M5: NNN (J2, K2) evolution and measurement (SPEC §6 M5).

Acceptance (a), gate routing against exact vectors: tests/test_gates.py::test_gates_on_obc_patch_match_exact
(every NNN class and path variant) and tests/test_routing.py (single path gates). Here:
- measured energies of an entangled NNN-evolved state on OBC patches equal the exact expectation value;
- (b) D = 1 energies with J2, K2 on the patch cells match the product-state minimizer
  (tests/test_product_states.py covers the sqrt3 cell);
- (c) the converged energy does not depend on the gate path (within truncation error);
- evolution runs on the (2, 2) and (6, 6) cells (SPEC §4.4).
NNN gates cannot be routed on the sqrt3 cell (every NNN pair shares a tensor; lattice.gate_paths).
"""

import numpy as np
import pytest

from bbh_tri import evolve, gates, lattice, measure, operators, states
from bbh_tri.hamiltonian import Model
from yastn_utils import apply_2site, peps_vector

MODEL = Model(0.7, J2=0.4, K2=-0.3, J_anis=0.6)


def exact_energy(psi, dims, model, ops):
    """<H>/<psi|psi> per site from the dense state vector of a finite PEPS, bonds from lattice.bonds."""
    p = operators.basis_permutation(ops)
    v, order = peps_vector(psi, *dims)
    v = v[np.ix_(*[p] * v.ndim)]
    Hv = np.zeros_like(v)
    for cls, h in model.bond_hamiltonians(ops).items():
        H = operators.as_matrix(ops, h)
        for a, b in lattice.bonds(psi.geometry, cls):
            Hv = Hv + apply_2site(v, order, H, a, b)
    return float(np.vdot(v, Hv).real / np.vdot(v, v).real) / len(order)


@pytest.mark.parametrize("dims", [(2, 3), (3, 2)])  # 2x3 holds 'nnn_k1', 3x2 'nnn_k2'
def test_energy_on_obc_patch_matches_exact_vector(dims):
    """After a few truncated Trotter steps with NNN gates (an entangled D = 3 state), the CTM
    energy per site, all classes including the knight windows, equals the exact one."""
    ops = operators.spin1("dense")
    geo = lattice.geometry("obc", dims)
    psi = states.random_product_peps(geo, ops, seed=4)
    from yastn.tn.fpeps import EnvBP, evolution_step_
    env = EnvBP(psi)
    for v in range(3):
        evolution_step_(env, gates.trotter2(gates.model_gates(geo, MODEL, ops, 0.1, v)), opts_svd={"D_total": 3, "tol": 1e-12})
        evolve.normalize_(psi)
    assert max(d for s in psi.sites() for d in psi[s].get_shape()[:4]) == 3
    e, by_class = measure.energy(psi, measure.ctm_env(psi, chi=81), ops, MODEL)
    assert {c for c in lattice.NNN_CLASSES if c in by_class} == {c for c in lattice.NNN_CLASSES if lattice.bonds(geo, c)}
    assert e == pytest.approx(exact_energy(psi, dims, MODEL, ops), abs=1e-10)


@pytest.mark.parametrize("dims", [(3, 3), (6, 6)])
def test_product_state_on_patch_cells_matches_mean_field(dims):
    """(b) The optimized 3-sublattice product state on a patch cell: CTM energy = minimizer's."""
    ops = operators.spin1("dense", default_dtype="complex128")
    model = Model(0.3, J2=0.4, K2=-0.2)
    e_mf, vs = states.optimize_product_state(model, restarts=2)
    psi = states.product_peps(lattice.geometry("patch", dims), vs, ops)
    e, by_class = measure.energy(psi, measure.ctm_env(psi, chi=1), ops, model)
    assert set(by_class) == set(model.couplings())
    assert e == pytest.approx(e_mf, abs=1e-10)


@pytest.mark.parametrize("kind", ["FM", "FQ"])
def test_uniform_product_state_on_2x2_cell(kind):
    """(b) on the (2, 2) cell, which cannot hold 3-sublattice order: uniform seeds."""
    ops = operators.spin1("dense")
    model = Model(1.2, J2=0.3, K2=0.1)
    psi = states.product_peps(lattice.geometry("patch", (2, 2)), states.seed_vectors(kind), ops)
    e, _ = measure.energy(psi, measure.ctm_env(psi, chi=1), ops, model)
    assert e == pytest.approx(states.product_energy(model, states.seed_vectors(kind)), abs=1e-12)


@pytest.mark.slow
def test_energy_invariant_under_gate_path():
    """(c) theta = 0, J2 = 0.1, D = 2, (3, 3) cell: each fixed NNN path and alternating paths
    converge to the same energy within the truncation error (here ~5e-2 per step; measured
    spread ~4e-4; ~4 min)."""
    ops = operators.spin1("dense")
    model = Model(0.0, J2=0.1)
    out = {}
    for pv in (0, 1, None):
        psi = states.random_product_peps(lattice.geometry("patch", (3, 3)), ops, seed=1)
        r = evolve.evolve(psi, model, ops, 2, schedule=(0.1,), max_steps=240, tol=1e-6, path_variant=pv)
        assert r.stages[-1].converged
        out[pv] = r.energy
    assert max(out.values()) - min(out.values()) < 1e-3, out
    assert all(e < -1.5 for e in out.values())  # well below the D = 1 value -1.2 (3 x J2 above -1.5)


@pytest.mark.slow
@pytest.mark.parametrize("dims", [(2, 2), (6, 6)])
def test_evolution_runs_on_patch_cells(dims):
    """SPEC §4.4 cells: a few NNN Trotter steps lower the energy of a random product state."""
    ops = operators.spin1("dense")
    model = Model(0.0, J2=0.1, K2=0.05)
    psi = states.random_product_peps(lattice.geometry("patch", dims), ops, seed=2)
    e0, _ = measure.energy(psi, measure.ctm_env(psi, chi=1), ops, model)
    r = evolve.evolve(psi, model, ops, 2, schedule=(0.1,), max_steps=6, check_every=6)
    assert np.isfinite(r.energy) and r.energy < e0 - 0.1
    assert set(r.class_energies) == set(model.couplings())


# --- BP start on sqrt3 at J2 != 0 (NN-only BP, then the full H) ---------------------------------

def test_nnn_routable():
    from bbh_tri import lattice
    assert not lattice.nnn_routable(lattice.geometry("sqrt3"))
    for dims in ((2, 2), (3, 3)):
        assert lattice.nnn_routable(lattice.geometry("patch", dims=dims))


def test_bp_gates_record_key(tmp_path):
    from bbh_tri import runs
    o = {**runs.VARIATIONAL, "seed": "bp:AFQ", "theta_over_pi": 0.194, "J2": 0.2}
    assert runs.bp_gates(o) == "nn"
    assert runs.bp_gates({**o, "J2": 0.0}) is None  # full H: unchanged record
    assert runs.bp_gates({**o, "cell": "patch", "cell_dims": [2, 2]}) is None
    assert runs.bp_gates({**o, "seed": "AFQ"}) is None  # not a BP start
    assert runs.bp_gates({**o, "J2": 0.0, "K2": 0.1}) == "nn"
    assert runs.bp_gates({**o, "cell": "patch", "cell_dims": [2, 2], "bp_gates": "nn"}) == "nn"  # on request
    assert runs.bp_gates({**o, "J2": 0.0, "bp_gates": "nn"}) is None  # nothing left out
    with pytest.raises(ValueError, match="bp_gates"):
        runs.bp_gates({**o, "bp_gates": "full"})
    info = runs._run_provenance(str(tmp_path / "r"), o, bp_gates="nn")
    assert info["init"]["bp_gates"] == "nn"
    assert "bp_gates" not in runs._run_provenance(str(tmp_path / "s"), {**o, "J2": 0.0})["init"]


@pytest.mark.parametrize("name", ["AFM3_120", "FQ", "AFQ"])
def test_bp_seed_on_sqrt3_with_j2_is_entangled(name):
    """Before: 'no square-NN path'. Now the NN-only BP start reaches D on every bond."""
    from bbh_tri import runs
    for cplx in (False, True):
        psi = runs.seed_state(f"bp:{name}", 2, 0.194 * np.pi, J2=0.2, schedule=(0.1,), complex_=cplx)
        assert all(d == 2 for s in psi.sites() for d in psi[s].get_shape()[:4])
        assert all(psi[s].yastn_dtype == ("complex128" if cplx else "float64") for s in psi.sites())


@pytest.mark.ad
@pytest.mark.parametrize("name, cplx", [("AFM3_120", False), ("AFM3_120", True), ("FQ", True), ("AFQ", False),
                                        ("AFQ", True)])
def test_variational_fp_on_sqrt3_with_j2_from_bp(tmp_path, name, cplx):
    pytest.importorskip("torch")
    from bbh_tri import runs
    cfg = {"task": "variational", "theta_over_pi": 0.194, "J2": 0.2, "D": 2, "chi": 8, "seed": f"bp:{name}",
           "cell": "sqrt3", "ad": "fp", "complex": cplx, "schedule": [0.1], "max_steps": 1, "validate_chi": [8],
           "corr_rmax": 0, "out": str(tmp_path / "c")}
    rec = runs.run_variational(cfg, log=lambda *a, **k: None)
    assert rec["init"]["bp_gates"] == "nn" and rec["status"] in ("max_steps", "converged", "stalled")
    assert {"nnn_d", "nnn_k1", "nnn_k2"} <= set(next(iter(rec["validation"]["class_energies"].values())))
    assert (rec["validation"]["chirality"]["mean_abs"] > 0) == cplx


@pytest.mark.ad
def test_window_checkpoint_keeps_loss_and_gradient():
    """measure.window_checkpoint recomputes the knight windows in the backward pass: same loss and
    gradient (to roundoff) at K != 0 on (2, 2), complex."""
    torch = pytest.importorskip("torch")
    from bbh_tri import runs, variational as var
    model = Model(0.194 * np.pi, J2=0.2)
    psi = runs.seed_state("STRIPE", 2, model.theta, cell="patch", cell_dims=[2, 2], noise=0.3, complex_=True)
    out = []
    for on in (False, True):
        ch = var.Chain(var.convert(psi, var.torch_ops(dtype="complex128").config), model,
                       var.torch_ops(dtype="complex128"), 8, window_checkpoint=on)
        with var.exact_svd_backward(ch.kept_degenerate):
            E, by_class = ch.loss()
            E.backward()
        assert {"nnn_k1", "nnn_k2"} <= set(by_class) and ch.chi_eff() <= 8
        out.append((float(E), [p.grad.clone() for p in ch.params]))
    assert out[0][0] == pytest.approx(out[1][0], abs=1e-12)
    for g0, g1 in zip(out[0][1], out[1][1]):
        assert torch.allclose(g0, g1, rtol=1e-9, atol=1e-12)
    assert runs.VARIATIONAL["window_checkpoint"] is False  # opt-in; default unchanged


def test_bp_gates_nn_on_patch_cell(capsys):
    """bp_gates = "nn": NN-only BP start also where NNN paths exist ((2, 2)); the state reaches D."""
    from bbh_tri import runs
    psi = runs.seed_state("bp:STRIPE", 2, 0.194 * np.pi, cell="patch", cell_dims=[2, 2], J2=0.25,
                          schedule=(0.1,), bp_gates="nn")
    assert "bp_gates = nn" in capsys.readouterr().out
    assert all(d == 2 for s in psi.sites() for d in psi[s].get_shape()[:4])
