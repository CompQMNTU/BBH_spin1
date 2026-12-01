"""Product (D = 1) states: seeds, mean-field energy and the general 3-sublattice minimizer (SPEC §3).

Single-site states are numpy 3-vectors in the canonical basis Sz = (+1, 0, -1)
(``operators.as_matrix`` convention); sublattice k = lattice.sublattice(site) = (col - row) mod 3.

On the sqrt3 x sqrt3 cell every NN class connects the three sublattice pairs (AB, BC, CA) once
and every NNN class connects each sublattice to itself, so for a product state
    E/site = sum_NN-classes a_c <h_c>_{AB,BC,CA} / 3 + sum_NNN-classes a_c <h_c>_{AA,BB,CC} / 3.
"""

import numpy as np
import scipy.optimize
import yastn
import yastn.tn.fpeps as fpeps

from . import lattice, operators

SQRT2 = np.sqrt(2)


def basis_state(sz):
    """|Sz = sz> in the canonical basis (+1, 0, -1)."""
    v = np.zeros(3)
    v[(1, 0, -1).index(sz)] = 1.0
    return v


def seed_vectors(kind):
    """Sublattice states (A, B, C) for the phase seeds of SPEC §3 / §4.5.

    'FM' all |+1> (moment along z); 'FQ' all |0> (director along z); 'AFQ' directors x, y, z,
    i.e. the time-reversal-invariant states |x> ~ |-1> - |+1>, |y> ~ |-1> + |+1> (real after a
    global phase), |z> = |0>; 'SU3' the orthogonal triad |+1>, |0>, |-1>.
    With J = cos(theta), K = sin(theta): E_SU3 = -J + 4K and E_AFQ = 3K, equal wherever J = K
    (theta = pi/4 and 5pi/4). 'AFM3_120' the 120° coherent states (full moment). The AFM3 product
    optimum has a theta-dependent reduced moment: :func:`afm3_vectors` (seed name 'AFM3' in
    ``runs.seed_state``) or :func:`optimize_product_state`.
    """
    up, zero, down = basis_state(1), basis_state(0), basis_state(-1)
    if kind == "FM":
        return (up, up, up)
    if kind == "FQ":
        return (zero, zero, zero)
    if kind == "AFQ":
        return ((down - up) / SQRT2, (down + up) / SQRT2, zero)
    if kind == "SU3":
        return (up, zero, down)
    if kind == "AFM3_120":  # 120° spin-coherent states in the xz plane (full moment); real
        return tuple(_rotate_y(2 * np.pi * k / 3) @ up for k in range(3))
    if kind in FOUR_SUBLATTICE:
        return _four_sublattice_vectors(kind)
    raise ValueError(f"unknown seed {kind!r}")


# Seeds on the 4 sublattices of lattice.sublattice4 (cells with even dims, e.g. (2, 2)); see
# seed_pattern. STRIPE_<c>: collinear |+1>/|-1> stripes (moment along z, Sz eigenstates, so also U1),
# ordered at one M point; NN bonds of class c are ferromagnetic, the other two classes
# antiferromagnetic (each site: 2 parallel, 4 antiparallel NN). STRIPE = STRIPE_H. TETRA: spin-coherent
# states along the four tetrahedron directions (non-coplanar, full moment, order at all three M
# points); complex: a real state in the canonical basis has <Sy> = 0 and zero scalar chirality.
FOUR_SUBLATTICE = ("STRIPE", "STRIPE_H", "STRIPE_V", "STRIPE_D", "TETRA")
# stripe label of a site (0: |+1>, 1: |-1>) per ferromagnetic class, as a function of sublattice4
_STRIPE_SIGNS = {"STRIPE_H": (0, 0, 1, 1),   # row parity: chains along a1 ferro
                 "STRIPE_V": (0, 1, 0, 1),   # column parity: (1, 0) bonds ferro
                 "STRIPE_D": (0, 1, 1, 0)}   # (row + col) parity: (-1, 1) bonds ferro
TETRA_COS = -1 / 3  # cos of the angle between two tetrahedron directions


def tetra_directions():
    """Unit vectors (x, y, z) of the TETRA seed per sublattice4: n0 = z, n1, n2, n3 at polar angle
    arccos(-1/3) and azimuth 0, 2pi/3, 4pi/3. n0 . (n1 x n2) = +4/(3 sqrt3)."""
    a = np.arccos(TETRA_COS)
    return [np.array([0.0, 0.0, 1.0])] + [np.array([np.sin(a) * np.cos(p), np.sin(a) * np.sin(p), np.cos(a)])
                                          for p in (0.0, 2 * np.pi / 3, 4 * np.pi / 3)]


def coherent_state(n):
    """Spin-1 coherent state with <S> = n (unit vector): exp(-i phi Sz) exp(-i theta Sy) |+1>."""
    n = np.asarray(n, dtype=float) / np.linalg.norm(n)
    theta, phi = np.arccos(np.clip(n[2], -1, 1)), np.arctan2(n[1], n[0])
    v = _rotate_y(theta) @ basis_state(1)
    if abs(np.sin(theta)) < 1e-15:
        return v
    return np.exp(-1j * phi * np.array([1, 0, -1])) * v


def _four_sublattice_vectors(kind):
    if kind == "TETRA":
        return tuple(coherent_state(n) for n in tetra_directions())
    up, down = basis_state(1), basis_state(-1)
    return tuple((up, down)[k] for k in _STRIPE_SIGNS["STRIPE_H" if kind == "STRIPE" else kind])


def seed_pattern(kind):
    """(vectors, sublattice function) of a named product seed: :func:`seed_vectors` with
    ``lattice.sublattice4`` for the 4-sublattice seeds, ``lattice.sublattice`` otherwise."""
    return seed_vectors(kind), (lattice.sublattice4 if kind in FOUR_SUBLATTICE else lattice.sublattice)


def _rotate_y(phi):
    """exp(-i phi Sy) in the canonical basis (real)."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[(1 + c) / 2, -s / SQRT2, (1 - c) / 2],
                     [s / SQRT2, c, -s / SQRT2],
                     [(1 - c) / 2, s / SQRT2, (1 + c) / 2]])


def afm3_vectors(model):
    """AFM3 product seed at ``model``: the best state of the 120° coplanar family
    R_y(2 pi k / 3) (cos b |+1> + sin b |-1>), k = 0, 1, 2, over the one parameter b.

    Real, unlike :func:`optimize_product_state`'s output; b != 0 reduces the moment (b = 0 is the
    120° coherent state ``seed_vectors('AFM3_120')``). For the NN model this family reaches the
    general product optimum wherever it is AFM3-like (checked to 1e-10 at theta = 0 and
    1.66-1.95 pi; tests). Returns (energy, (A, B, C)).
    """
    def vectors(b):
        v = np.array([np.cos(b), 0.0, np.sin(b)])
        return tuple(_rotate_y(2 * np.pi * k / 3) @ v for k in range(3))
    res = scipy.optimize.minimize_scalar(lambda b: product_energy(model, vectors(b)), bounds=(-np.pi / 4, np.pi / 4),
                                         method="bounded", options={"xatol": 1e-12})
    return float(res.fun), vectors(res.x)


def _bond_terms(model, ops):
    """[(9x9 bond Hamiltonian in the canonical basis, sublattice pairs)] for the classes of ``model``."""
    nn, nnn = [(0, 1), (1, 2), (2, 0)], [(0, 0), (1, 1), (2, 2)]
    return [(operators.as_matrix(ops, h), nn if c in lattice.NN_CLASSES else nnn)
            for c, h in model.bond_hamiltonians(ops).items()]


def _energy(terms, vs):
    return sum(np.real(np.vdot(np.kron(vs[a], vs[b]), H @ np.kron(vs[a], vs[b]))) for H, pairs in terms for a, b in pairs) / 3


def product_energy(model, vectors, ops=None):
    """Mean-field E/site of the 3-sublattice product state ``vectors`` = (A, B, C)."""
    ops = operators.spin1("dense") if ops is None else ops
    vs = [np.asarray(v, dtype=complex) / np.linalg.norm(v) for v in vectors]
    return float(_energy(_bond_terms(model, ops), vs))


def _to_vectors(x):
    z = x[:9] + 1j * x[9:]
    return [z[3 * k:3 * k + 3] / np.linalg.norm(z[3 * k:3 * k + 3]) for k in range(3)]


def optimize_product_state(model, restarts=20, seed=0):
    """Lowest-energy general 3-sublattice product state (complex single-site states).

    Minimizes :func:`product_energy` with L-BFGS from the seeds of :func:`seed_vectors` plus
    ``restarts`` random starts. Returns (energy, (A, B, C)). This is the AFM3 seed of SPEC §3: the
    optimum is a reduced-moment coplanar state, not the 120° coherent state.
    """
    terms = _bond_terms(model, operators.spin1("dense"))
    rng = np.random.default_rng(seed)
    starts = [np.concatenate([np.concatenate(v), np.zeros(9)]) for v in map(seed_vectors, ("FM", "FQ", "AFQ", "SU3"))]
    starts += [rng.normal(size=18) for _ in range(restarts)]
    best = None
    for x0 in starts:
        res = scipy.optimize.minimize(lambda x: _energy(terms, _to_vectors(x)), x0, method="L-BFGS-B",
                                      options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000})
        if best is None or res.fun < best.fun:
            best = res
    return float(best.fun), tuple(_to_vectors(best.x))


def moment(v, ops=None):
    """|<S>| of a single-site state."""
    ops = operators.spin1("dense") if ops is None else ops
    v = np.asarray(v, dtype=complex) / np.linalg.norm(v)
    return operators.vector_norm({k: np.vdot(v, operators.as_matrix(ops, s) @ v)
                                  for k, s in operators.spin_vector(ops).items()})


def product_peps(geo, vectors, ops, sublattice=None):
    """D = 1 PEPS on ``geo`` with site state vectors[sublattice(site)] (default
    ``lattice.sublattice``, the 3-sublattice map; ``lattice.sublattice4`` for 4-sublattice seeds).

    A ``sublattice`` given explicitly must fit the cell (``lattice.compatible``; e.g. 4-sublattice
    seeds need even dims), else ValueError. Vectors are in the canonical basis. Complex vectors need a complex config
    (``operators.spin1(..., default_dtype='complex128')``); with a symmetry each vector must be a
    charge eigenstate (in U1xU1 and Z2xZ2 its phase is dropped).
    """
    if sublattice is None:
        sublattice = lattice.sublattice
    elif not lattice.compatible(geo, lambda s: _key(vectors[sublattice(s)])):
        raise ValueError(f"this seed pattern does not fit the unit cell {type(geo).__name__}(dims={geo.dims}, "
                         f"full_patch={getattr(geo, 'full_patch', None)}); 4-sublattice seeds need a patch cell "
                         "with even dims such as cell: patch, cell_dims: [2, 2]")
    tensors = {}
    for s in geo.sites():
        v = np.asarray(vectors[sublattice(s)])
        if np.iscomplexobj(v) and np.any(v.imag != 0) and operators.is_dense(ops) \
                and "complex" not in str(ops.config.default_dtype):
            raise ValueError("complex state vector needs a complex config")
        tensors[s] = operators.state_vector(ops, v)
    return fpeps.product_peps(geo, tensors)


def _key(v):
    return tuple(np.round(np.asarray(v, dtype=complex), 12))


def random_product_peps(geo, ops, seed=0):
    """D = 1 PEPS with an independent random real state on every site of ``geo`` (dense only)."""
    if not operators.is_dense(ops):
        raise ValueError("random product states need a dense config")
    rng = np.random.default_rng(seed)
    basis = [ops.vec_z(val=sz) for sz in (1, 0, -1)]
    tensors = {}
    for s in geo.sites():
        c = rng.normal(size=3)
        tensors[s] = c[0].item() * basis[0] + c[1].item() * basis[1] + c[2].item() * basis[2]
    return fpeps.product_peps(geo, tensors)


def to_dense(psi, ops, dense_ops=None):
    """Dense copy of a symmetric PEPS (``ops`` its operator set); the state is unchanged. Used to
    cross-check symmetric runs.

    Site tensors have legs (t, l, b, r, p) with p = fused (physical, ancilla), the ancilla being
    one-dimensional and carrying the charge of a product-state seed. Each virtual leg is expanded
    over the union of the sectors on both ends of its bond (a tensor lists only the sectors of its
    own blocks), the physical leg over the full local space and then rotated to the canonical basis.
    """
    dense_ops = operators.spin1("dense") if dense_ops is None else dense_ops
    B = operators.basis_matrix(ops)
    other = {0: ("t", 2), 1: ("l", 3), 2: ("b", 0), 3: ("r", 1)}
    phys = ops.space()
    tensors = {}
    for s in psi.sites():
        t = psi[s].unfuse_legs(axes=4)  # (t, l, b, r, physical, ancilla)
        legs = {4: phys if t.s[4] == phys.s else phys.conj()}
        for ax, (d, oax) in other.items():
            nb = psi.nn_site(s, d)
            own = t.get_legs(axes=ax)
            legs[ax] = own if nb is None else yastn.legs_union(own, psi[nb].get_legs(axes=oax).conj())
        a = np.moveaxis(np.tensordot(t.to_numpy(legs=legs), B, axes=((4,), (1,))), -1, 4)  # physical -> canonical
        if np.abs(a.imag).max() <= 1e-14 * np.abs(a).max():
            a = a.real
        T = yastn.Tensor(config=dense_ops.config, s=t.s, dtype="complex128" if np.iscomplexobj(a) else "float64")
        T.set_block(val=a, Ds=a.shape)
        tensors[s] = T.fuse_legs(axes=(0, 1, 2, 3, (4, 5)))
    return fpeps.Peps(psi.geometry, tensors=tensors)
