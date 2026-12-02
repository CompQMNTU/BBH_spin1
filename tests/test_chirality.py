"""4-sublattice seeds (STRIPE_*, TETRA), scalar chirality and the J_chi term.

Reference values are exact product-state numbers computed here with plain numpy (spin matrices,
coherent-state vectors and triangle orientations from Cartesian positions), independently of
``bbh_tri``'s operators and lattice tables.
"""

import numpy as np
import pytest
import scipy.linalg as sl
import yastn

from bbh_tri import gates, lattice, measure, operators, runs, states, variational as var
from bbh_tri.hamiltonian import Model

SQ2 = np.sqrt(2)
SP = np.array([[0, SQ2, 0], [0, 0, SQ2], [0, 0, 0]], dtype=complex)  # canonical basis (+1, 0, -1)
SX, SY, SZ = (SP + SP.T) / 2, (SP - SP.T) / 2j, np.diag([1.0, 0, -1]).astype(complex)
SPIN = (SX, SY, SZ)
I3 = np.eye(3)
CHI_TETRA = 4 / (3 * np.sqrt(3))  # n_i . (n_j x n_k) of three tetrahedron directions, right-handed


def chirality_matrix():
    """27x27 sum_abc eps_abc S^a (x) S^b (x) S^c."""
    eps = np.zeros((3, 3, 3))
    for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        eps[a, b, c], eps[a, c, b] = 1, -1
    return sum(eps[a, b, c] * np.kron(np.kron(SPIN[a], SPIN[b]), SPIN[c])
               for a in range(3) for b in range(3) for c in range(3) if eps[a, b, c])


def three_site_matrix(ops, T):
    """yastn three-site operator (out0, in0, out1, in1, out2, in2) -> 27x27 in the canonical basis."""
    leg = ops.space()
    a = T.to_numpy(legs={i: leg if s == leg.s else leg.conj() for i, s in enumerate(T.s)})
    p = operators.basis_permutation(ops)
    return a[np.ix_(p, p, p, p, p, p)].transpose(0, 2, 4, 1, 3, 5).reshape(27, 27)


def moment(v):
    v = np.asarray(v, dtype=complex) / np.linalg.norm(v)
    return np.real([np.vdot(v, S @ v) for S in SPIN])


def position(site):
    """Cartesian position: step (0, 1) -> (1, 0), step (1, 0) -> (1/2, sqrt3/2)."""
    r, c = site
    return np.array([c + r / 2, r * np.sqrt(3) / 2])


def ccw(sites):
    """Whether three sites are in counterclockwise order in the plane."""
    p0, p1, p2 = map(position, sites)
    (ax, ay), (bx, by) = p1 - p0, p2 - p0  # z of the 2D cross product (np.cross on 2-vectors raises in numpy >= 2.5)
    return ax * by - ay * bx > 0


def bond_matrix(J, K):
    ss = sum(np.kron(S, S) for S in SPIN)
    return J * ss + K * ss @ ss


def product_energy4(model, vectors, geo):
    """E/site of a 4-sublattice product state on an infinite patch cell, from numpy bond matrices."""
    vs = [np.asarray(v, dtype=complex) / np.linalg.norm(v) for v in vectors]
    e = 0.0
    for cls, (J, K) in model.couplings().items():
        H = bond_matrix(J, K)
        v = lattice.VECTORS[cls]
        vals = []
        for s in geo.sites():
            t = (s[0] + v[0], s[1] + v[1])
            w = np.kron(vs[lattice.sublattice4(s)], vs[lattice.sublattice4(t)])
            vals.append(np.real(np.vdot(w, H @ w)))
        e += np.mean(vals)
    return e


# --- operators -------------------------------------------------------------------------------

@pytest.mark.parametrize("sym", ["dense", "U1"])
def test_chirality_operator_matches_levi_civita(sym):
    ops = operators.spin1(sym)
    M = three_site_matrix(ops, operators.chirality(ops))
    assert np.abs(M - chirality_matrix()).max() < 1e-12
    assert np.abs(M - M.conj().T).max() < 1e-12


def test_chirality_terms_unavailable_for_matrix_built_symmetries():
    with pytest.raises(TypeError):
        operators.chirality_terms(operators.spin1("Z2xZ2"))


# --- lattice ---------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["up", "down"])
def test_triangles_are_nn_and_counterclockwise(kind):
    geo = lattice.geometry("patch", (2, 2))
    ts = lattice.triangles(geo, kind)
    assert [a for a, _ in ts] == list(geo.sites())  # one triangle of each kind per site
    for _, sites in ts:
        assert ccw(sites)
        for i in range(3):
            d = np.linalg.norm(position(sites[i]) - position(sites[(i + 1) % 3]))
            assert d == pytest.approx(1.0)
        # the 4-sublattice map puts the three sites on different sublattices
        assert len({lattice.sublattice4(s) for s in sites}) == 3


def test_compatible_cells():
    stripe_h = lambda s: s[0] % 2  # noqa: E731
    assert lattice.compatible(lattice.geometry("patch", (2, 2)), stripe_h)
    assert lattice.compatible(lattice.geometry("patch", (2, 3)), stripe_h)
    assert not lattice.compatible(lattice.geometry("patch", (3, 3)), stripe_h)
    assert not lattice.compatible(lattice.geometry("sqrt3"), stripe_h)
    assert lattice.compatible(lattice.geometry("sqrt3"), lattice.sublattice)
    assert not lattice.compatible(lattice.geometry("patch", (2, 2)), lattice.sublattice)
    assert not lattice.compatible(lattice.geometry("patch", (13, 2)), stripe_h)  # boundary beyond 12 rows
    assert not lattice.compatible(lattice.geometry("patch", (2, 13)), lambda s: s[1] % 2)
    assert lattice.compatible(lattice.geometry("patch", (14, 2)), stripe_h)


# --- seeds -----------------------------------------------------------------------------------

@pytest.mark.parametrize("kind, ferro", [("STRIPE", "h"), ("STRIPE_H", "h"), ("STRIPE_V", "v"), ("STRIPE_D", "d")])
def test_stripe_seed_has_one_ferro_nn_class(kind, ferro):
    vs, sub = states.seed_pattern(kind)
    for s in [(r, c) for r in range(4) for c in range(4)]:
        m0 = moment(vs[sub(s)])
        assert np.allclose(np.abs(m0), [0, 0, 1])
        for cls, v in lattice.NN.items():
            m1 = moment(vs[sub((s[0] + v[0], s[1] + v[1]))])
            assert np.dot(m0, m1) == pytest.approx(1.0 if cls == ferro else -1.0)


def test_tetra_seed_points_along_the_tetrahedron():
    vs, sub = states.seed_pattern("TETRA")
    assert sub is lattice.sublattice4
    ns = [moment(v) for v in vs]
    for n, ref in zip(ns, states.tetra_directions()):
        assert np.allclose(n, ref, atol=1e-12)  # full moment along n
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.dot(ns[i], ns[j]) == pytest.approx(-1 / 3)
    assert np.dot(ns[0], np.cross(ns[1], ns[2])) == pytest.approx(CHI_TETRA)
    assert np.iscomplexobj(vs)


@pytest.mark.parametrize("kind", ["TETRA", "STRIPE_V", "STRIPE_D"])
def test_four_sublattice_seed_rejects_incompatible_cells(kind):
    ops = operators.spin1("dense", default_dtype="complex128")
    vs, sub = states.seed_pattern(kind)
    for geo in (lattice.geometry("sqrt3"), lattice.geometry("patch", (3, 3)), lattice.geometry("patch", (2, 3))):
        with pytest.raises(ValueError, match="does not fit"):
            states.product_peps(geo, vs, ops, sublattice=sub)


# --- product states through the CTM pipeline -------------------------------------------------

MODELS = [Model(0.0, J2=0.3), Model(0.194 * np.pi, J2=0.082), Model(0.15 * np.pi, J2=0.25, K2=-0.1),
          Model(1.8 * np.pi, J2=0.1, J_anis=0.7)]


@pytest.mark.parametrize("kind", ["STRIPE_H", "STRIPE_V", "STRIPE_D", "TETRA"])
@pytest.mark.parametrize("model", MODELS, ids=lambda m: f"th{m.theta:.2f}_J2{m.J2}_K2{m.K2}_a{m.J_anis}")
def test_four_sublattice_product_energy(kind, model):
    """(2, 2) cell, D = 1: CTM energy = numpy product energy; chirality per triangle = n.(n x n)."""
    ops = operators.spin1("dense", default_dtype="complex128")
    geo = lattice.geometry("patch", (2, 2))
    vs, sub = states.seed_pattern(kind)
    psi = states.product_peps(geo, vs, ops, sublattice=sub)
    env = measure.ctm_env(psi, chi=1)
    E, _ = measure.energy(psi, env, ops, model)
    assert E == pytest.approx(product_energy4(model, vs, geo), abs=1e-10)
    chi = measure.chirality(psi, env, ops)
    for kind_t in ("up", "down"):
        assert len(chi[kind_t]) == 4
        for anchor, sites in lattice.triangles(geo, kind_t):
            n = [moment(vs[lattice.sublattice4(s)]) for s in sites]
            assert chi[kind_t][anchor] == pytest.approx(np.dot(n[0], np.cross(n[1], n[2])), abs=1e-10)
            assert chi[kind_t][anchor] == pytest.approx(CHI_TETRA if kind == "TETRA" else 0.0, abs=1e-10)


def test_stripe_beats_120_at_large_j2():
    """theta = 0, J2 = 0.3, D = 1: stripe E = -1 - J2 = -1.3 (exact), 120° coherent E = -3/2 + 3 J2 = -0.6."""
    model = Model(0.0, J2=0.3)
    ops = operators.spin1("dense")
    vs, sub = states.seed_pattern("STRIPE")
    psi = states.product_peps(lattice.geometry("patch", (2, 2)), vs, ops, sublattice=sub)
    E, _ = measure.energy(psi, measure.ctm_env(psi, chi=1), ops, model)
    assert E == pytest.approx(-1.3, abs=1e-12)
    psi3 = states.product_peps(lattice.geometry("sqrt3"), states.seed_vectors("AFM3_120"), ops)
    E3, _ = measure.energy(psi3, measure.ctm_env(psi3, chi=1), ops, model)
    assert E3 == pytest.approx(-0.6, abs=1e-12)


def test_random_noncoplanar_product_chirality_and_orientation():
    """Random coherent states on the 4 sublattices: each triangle gives n_i.(n_j x n_k) in the
    counterclockwise order found from Cartesian positions, also on a (4, 4) cell."""
    rng = np.random.default_rng(3)
    ns = [x / np.linalg.norm(x) for x in rng.normal(size=(4, 3))]
    vs = [states.coherent_state(n) for n in ns]
    ops = operators.spin1("dense", default_dtype="complex128")
    geo = lattice.geometry("patch", (4, 4))
    psi = states.product_peps(geo, vs, ops, sublattice=lattice.sublattice4)
    env = measure.ctm_env(psi, chi=1)
    chi = measure.chirality(psi, env, ops)
    for kind, offs in [("up", [(0, 0), (0, 1), (1, 0)]), ("down", [(0, 1), (1, 1), (1, 0)])]:
        for s in geo.sites():
            sites = [(s[0] + a, s[1] + b) for a, b in offs]
            if not ccw(sites):
                sites = sites[::-1]
            n = [ns[lattice.sublattice4(t)] for t in sites]
            assert chi[kind][s] == pytest.approx(np.dot(n[0], np.cross(n[1], n[2])), abs=1e-10)
    rec = measure.chirality_summary(chi)
    vals = list(chi["up"].values()) + list(chi["down"].values())
    assert rec["mean"] == pytest.approx(np.mean(vals)) and rec["mean_abs"] == pytest.approx(np.mean(np.abs(vals)))
    assert set(rec["up"]) == {str(tuple(s)) for s in geo.sites()}


@pytest.mark.parametrize("seed", ["AFM3_120", "AFQ", "SU3"])
def test_coplanar_and_quadrupolar_states_have_no_chirality(seed):
    ops = operators.spin1("dense")
    psi = states.product_peps(lattice.geometry("sqrt3"), states.seed_vectors(seed), ops)
    chi = measure.chirality(psi, measure.ctm_env(psi, chi=1), ops)
    assert all(abs(v) < 1e-12 for k in ("up", "down") for v in chi[k].values())
    assert len(chi["up"]) == len(chi["down"]) == 3


def test_u1_product_state_chirality():
    ops = operators.spin1("U1")
    vs, sub = states.seed_pattern("STRIPE")
    psi = states.product_peps(lattice.geometry("patch", (2, 2)), vs, ops, sublattice=sub)
    chi = measure.chirality(psi, measure.ctm_env(psi, chi=1), ops)
    assert all(abs(v) < 1e-12 for k in ("up", "down") for v in chi[k].values())


# --- J_chi -----------------------------------------------------------------------------------

def test_j_chi_energy_adds_chirality_per_triangle():
    ops = operators.spin1("dense", default_dtype="complex128")
    vs, sub = states.seed_pattern("TETRA")
    psi = states.product_peps(lattice.geometry("patch", (2, 2)), vs, ops, sublattice=sub)
    env = measure.ctm_env(psi, chi=1)
    E0, c0 = measure.energy(psi, env, ops, Model(0.3, J2=0.1))
    E1, c1 = measure.energy(psi, env, ops, Model(0.3, J2=0.1, J_chi=-0.4))
    assert "tri_up" not in c0
    assert c1["tri_up"] == pytest.approx(-0.4 * CHI_TETRA) and c1["tri_down"] == pytest.approx(-0.4 * CHI_TETRA)
    assert E1 == pytest.approx(E0 - 0.8 * CHI_TETRA, abs=1e-10)


@pytest.mark.parametrize("sym", ["dense", "U1"])
def test_up_triangle_gate_with_j_chi(sym):
    """Up-triangle MPO (path a, b, c) = exp(-tau (h_tri + J_chi chi(a, b, c))): (a, b, c) is counterclockwise."""
    ops = operators.spin1(sym)
    model = Model(0.7, J_chi=0.35)
    geo = lattice.geometry("sqrt3")
    g = gates.nn_gates(geo, model, ops, 0.2)[0]
    a, b, c = g.sites
    assert ccw((a, b, c))
    T = yastn.ncon(g.G, ([-1, -2, 1], [-3, -4, 1, 2], [-5, -6, 2]))
    h = bond_matrix(np.cos(0.7), np.sin(0.7))
    ac = np.kron(h, I3).reshape([3] * 6).transpose(0, 2, 1, 3, 5, 4).reshape(27, 27)
    H = np.kron(h, I3) + np.kron(I3, h) + ac + 0.35 * chirality_matrix()
    assert np.abs(three_site_matrix(ops, T) - sl.expm(-0.2 * H)).max() < 1e-12


def test_down_triangle_gates_with_j_chi():
    """Down-triangle gates along a -> d -> c (clockwise): exp(+tau J_chi chi(a, d, c))."""
    ops = operators.spin1("dense")
    geo = lattice.geometry("patch", (2, 2))
    gl = gates.chirality_gates(geo, Model(0.0, J_chi=0.5), ops, 0.1)
    assert gates.chirality_gates(geo, Model(0.0), ops, 0.1) == []
    assert len(gl) == 4
    for g, b in zip(gl, geo.sites()):
        a, d, c = g.sites
        assert {a, d, c} == {lattice.shift(b, o) for o in lattice.TRIANGLES["down"]}
        assert not ccw((a, d, c))
        assert len({geo.site2index(s) for s in g.sites}) == 3  # a valid gate path
        T = yastn.ncon(g.G, ([-1, -2, 1], [-3, -4, 1, 2], [-5, -6, 2]))
        assert np.abs(three_site_matrix(ops, T) - sl.expm(0.1 * 0.5 * chirality_matrix())).max() < 1e-12


def test_seed_task_tetra_and_j_chi_states_are_complex():
    psi = runs.seed_state("TETRA", 1, 0.0, cell="patch", cell_dims=[2, 2])
    assert all(psi[s].yastn_dtype == "complex128" for s in psi.sites())
    with pytest.raises(ValueError, match="does not fit"):
        runs.seed_state("TETRA", 1, 0.0)  # sqrt3 cell
    psi = runs.seed_state("STRIPE", 1, 0.0, cell="patch", cell_dims=[2, 2])
    assert all(psi[s].yastn_dtype == "float64" for s in psi.sites())
    psi = runs.seed_state("STRIPE", 1, 0.0, cell="patch", cell_dims=[2, 2], J_chi=0.1)
    assert all(psi[s].yastn_dtype == "complex128" for s in psi.sites())


def test_validate_records_chirality(tmp_path):
    from bbh_tri import io
    psi = runs.seed_state("TETRA", 1, 0.0, cell="patch", cell_dims=[2, 2])
    path = str(tmp_path / "tetra.pkl")
    io.save_state(path, psi)
    rec = runs.run_validate({"task": "validate", "state": path, "theta_over_pi": 0.0, "J2": 0.3, "chi": [1, 4],
                             "out": str(tmp_path / "v.json")})
    ch = rec["chirality"]
    assert ch["mean"] == pytest.approx(CHI_TETRA, abs=1e-10)
    assert ch["mean_up"] == pytest.approx(CHI_TETRA, abs=1e-10) and ch["mean_down"] == pytest.approx(CHI_TETRA, abs=1e-10)
    assert set(ch["up"]) == {"(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"}
    assert "J_chi" not in rec  # unchanged record fields when J_chi = 0
    assert io.read_json(str(tmp_path / "v.json"))["chirality"]["up"]["(0, 0)"] == pytest.approx(CHI_TETRA, abs=1e-10)


def test_j_chi_evolution_keeps_the_favoured_chirality():
    """D = 2 EnvBP on (2, 2) from TETRA at theta = 0: J_chi < 0 keeps chi > 0 and lowers E (sign
    consistency of gates and energy); J_chi > 0 drives chi below its start."""
    from bbh_tri import evolve
    out = {}
    for J_chi in (-1.0, 1.0):
        psi = runs.seed_state("TETRA", 2, 0.0, cell="patch", cell_dims=[2, 2])
        ops = operators.spin1("dense", default_dtype="complex128")
        model = Model(0.0, J_chi=J_chi)
        E0, _ = measure.energy(psi, measure.ctm_env(psi, 4), ops, model)
        res = evolve.evolve(psi, model, ops, 2, schedule=(0.05,), max_steps=40, check_every=20, tol=0)
        chi = measure.chirality_summary(measure.chirality(psi, measure.ctm_env(psi, 4), ops))
        out[J_chi] = (E0, res.energy, chi["mean"])
    assert out[-1.0][1] < out[-1.0][0] and out[-1.0][2] > 0.5
    assert out[1.0][1] < out[1.0][0] and out[1.0][2] < CHI_TETRA - 0.05


# --- AD ----------------------------------------------------------------------------------------

@pytest.mark.ad
def test_chain_meta_without_j_chi_is_unchanged():
    """Checkpoints made before the J_chi option keep resuming: J_chi = 0 is not in the meta."""
    pytest.importorskip("torch")
    ops = var.torch_ops()
    psi = states.product_peps(lattice.geometry("sqrt3"), states.seed_vectors("FM"), operators.spin1("dense"))
    ch = var.Chain(var.convert(var.pad(psi, 2), ops.config), Model(0.1), ops, chi=4)
    assert "J_chi" not in ch.meta["model"]
    ch = var.Chain(var.convert(var.pad(psi, 2), ops.config), Model(0.1, J_chi=0.2), ops, chi=4)
    assert ch.meta["model"]["J_chi"] == 0.2


@pytest.mark.slow
@pytest.mark.ad
def test_complex_j_chi_gradient_matches_fd():
    """Unrolled AD on a complex D = 2 (2, 2) state with J_chi and J2: AD = central differences."""
    pytest.importorskip("torch")
    psi = runs.seed_state("TETRA", 2, 0.0, cell="patch", cell_dims=[2, 2], noise=0.05)
    ops = var.torch_ops()
    ch = var.Chain(var.convert(psi, ops.config), Model(0.2, J2=0.1, J_chi=0.3), ops, chi=8)
    assert all(p.is_complex() for p in ch.params)
    E0 = ch.loss()[0].item()
    ch.step()  # leaves the gradient of the accepted point for check_gradient
    assert ch.history[-1]["energy"] < E0
    ok, checks, tol = ch.check_gradient(seed=1)
    assert ok, (checks, tol)


# --- complex seeds at J_chi = 0 (option `complex`) ----------------------------------------------

def _chi_of(psi, chi=4):
    ops = operators.spin1("dense", default_dtype="complex128")
    return measure.chirality_summary(measure.chirality(psi, measure.ctm_env(psi, chi), ops))


@pytest.mark.parametrize("seed, cell, dims", [("AFM3_120", "sqrt3", None), ("STRIPE", "patch", [2, 2]),
                                              ("random", "sqrt3", None)])
def test_complex_seed_is_complex_with_noise_on_every_entry(seed, cell, dims):
    real = runs.seed_state(seed, 2, 0.0, cell=cell, cell_dims=dims)
    assert all(real[s].yastn_dtype == "float64" for s in real.sites())  # default unchanged
    c1 = runs.seed_state(seed, 2, 0.0, cell=cell, cell_dims=dims, complex_=True)
    c2 = runs.seed_state(seed, 2, 0.0, cell=cell, cell_dims=dims, complex_=True)
    for s in real.sites():
        a, b = c1[s].to_numpy(), real[s].to_numpy()
        assert c1[s].yastn_dtype == "complex128"
        assert np.all(a.imag != 0)  # every entry, not only the padded ones
        rms = np.sqrt(np.mean(np.abs(b) ** 2))
        assert np.abs(a - b).max() < 10 * 1e-3 * rms  # relative size `noise`
        assert np.array_equal(a, c2[s].to_numpy())  # reproducible (rng)
    assert _chi_of(real)["mean_abs"] < 1e-12  # a real state has no chirality
    assert 0 < _chi_of(c1)["mean_abs"] < 1e-2  # the noise breaks time reversal, a little


def test_complex_seed_symmetric_and_noise_checks():
    psi = runs.seed_state("FM", 1, 0.25, sym="U1", complex_=True)
    t = psi[psi.sites()[0]]
    assert t.yastn_dtype == "complex128" and np.all(np.asarray(t._data).imag != 0)
    with pytest.raises(ValueError, match="noise > 0"):
        runs.seed_state("AFM3_120", 2, 0.0, noise=0.0, complex_=True)


def test_complex_init_key_only_when_set(tmp_path):
    """Records of real runs are unchanged (no 'complex' in init), old chains still resume, and a
    chain started real cannot continue as complex (or back)."""
    from bbh_tri import io
    out = str(tmp_path / "r")
    o = {**runs.VARIATIONAL, "seed": "AFM3_120"}
    info = runs._run_provenance(out, o)
    assert "complex" not in info["init"]
    io.write_json(out + ".run.json", info)
    open(out + ".pt", "w").close()
    runs._run_provenance(out, o)  # same options: resumes
    with pytest.raises(ValueError, match="was started with"):
        runs._run_provenance(out, {**o, "complex": True})
    io.write_json(out + ".run.json", {**info, "init": {**info["init"], "complex": True}})
    runs._run_provenance(out, {**o, "complex": True})
    with pytest.raises(ValueError, match="was started with"):
        runs._run_provenance(out, o)


@pytest.mark.ad
def test_real_start_has_no_imaginary_gradient_at_j_chi_0():
    """Why `complex` adds noise: at J_chi = 0 the energy is even under complex conjugation, so at a
    real state stored as complex the gradient has no imaginary part and L-BFGS stays real. A
    complex-noise start has an imaginary gradient; with J_chi != 0 a real start has one too."""
    pytest.importorskip("torch")
    from bbh_tri.yastn_compat import exact_svd_backward
    ops = var.torch_ops()

    def grads(psi, model):
        ch = var.Chain(var.convert(psi, ops.config), model, ops, chi=8)
        with exact_svd_backward(ch.kept_degenerate):
            ch.loss()[0].backward()
        g = np.concatenate([p.grad.detach().numpy().ravel() for p in ch.params])
        return np.abs(g.imag).max(), np.abs(g).max()

    real = runs._complex(runs.seed_state("AFM3_120", 2, 0.1, noise=0.05))
    im, tot = grads(real, Model(0.1 * np.pi))
    assert im < 1e-9 * tot
    im, tot = grads(real, Model(0.1 * np.pi, J_chi=0.3))
    assert im > 1e-4 * tot
    noisy = runs.seed_state("AFM3_120", 2, 0.1, noise=0.05, complex_=True)
    im, tot = grads(noisy, Model(0.1 * np.pi))
    assert im > 1e-4 * tot


@pytest.mark.ad
@pytest.mark.parametrize("cell, dims, seed, ad", [("sqrt3", None, "AFM3_120", "unrolled"), ("sqrt3", None, "AFM3_120", "fp"),
                                                  ("patch", [2, 2], "STRIPE", "unrolled")])
def test_variational_complex_seed_runs(tmp_path, cell, dims, seed, ad):
    """noise 0.05: with fp, a near-product start (noise 1e-3) keeps a CTM environment of dimension 1,
    and fp_ctmrg's gauge fixing then fails (ARPACK on a 1x1 operator), complex or not."""
    pytest.importorskip("torch")
    cfg = {"task": "variational", "theta_over_pi": 0.1, "D": 2, "chi": 8, "seed": seed, "cell": cell, "cell_dims": dims,
           "ad": ad, "complex": True, "noise": 0.05, "max_steps": 2, "validate_chi": [8], "corr_rmax": 0,
           "out": str(tmp_path / "c")}
    rec = runs.run_variational(cfg, log=lambda *a, **k: None)
    assert rec["options"]["complex"] is True and "J_chi" not in rec
    ch = rec["validation"]["chirality"]
    assert ch is not None and 0 < ch["mean_abs"] < 0.1
    from bbh_tri import io
    psi = io.load_state(str(tmp_path / "c.pkl"), operators.spin1("dense", default_dtype="complex128").config)
    assert all(psi[s].yastn_dtype == "complex128" for s in psi.sites())


@pytest.mark.slow
@pytest.mark.ad
@pytest.mark.parametrize("cell, dims, seed, ad", [("sqrt3", None, "AFM3_120", "fp"), ("patch", [2, 2], "STRIPE", "unrolled")])
def test_complex_seed_gradient_matches_fd_at_j_chi_0(cell, dims, seed, ad):
    """AD = central differences on a complex-noise state at J_chi = 0 (fp on sqrt3, unrolled on (2, 2))."""
    pytest.importorskip("torch")
    psi = runs.seed_state(seed, 2, 0.15, cell=cell, cell_dims=dims, noise=0.05, complex_=True)
    ops = var.torch_ops()
    ch = var.Chain(var.convert(psi, ops.config), Model(0.15 * np.pi, J2=0.05 if cell == "patch" else 0.0), ops,
                   chi=8, ad=ad)
    assert all(p.is_complex() for p in ch.params)
    E0 = ch.loss()[0].item()
    ch.step()
    assert ch.history[-1]["energy"] < E0
    ok, checks, tol = ch.check_gradient(seed=1)
    assert ok, (checks, tol)
