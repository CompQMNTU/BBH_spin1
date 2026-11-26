"""Measurements on a PEPS with a converged CTM environment (SPEC §2.2, §4.3).

Bond energies per class use reduced density matrices where YASTN has one ('h' rdm1x2, 'v' rdm2x1,
'd' rdm2x2_anti_diagonal, 'nnn_d' rdm2x2_diagonal). Knight-move NNN classes have none; they use
``measure_nsite_exact`` on the operator expansion of h = J S·S + K (S·S)^2 into single-site
products. Never use ``measure_nn()`` without a bond or ``geometry.bonds()`` (SPEC §1).

A two-site operator O (legs out1, in1, out2, in2) is evaluated against an rdm (legs s0, s0', s1,
s1') as tensordot(O, rdm, axes=((0, 1, 2, 3), (1, 0, 3, 2))) / Tr rdm; checked against
``measure_nn`` on a complex state with a non-Hermitian operator.
"""

import numpy as np
import yastn
import yastn.tn.fpeps as fpeps
from yastn.tn.fpeps import Site
from yastn.tn.fpeps.envs.rdm import rdm1x2, rdm2x1, rdm2x2_anti_diagonal, rdm2x2_diagonal

from . import lattice, operators
from .hamiltonian import energy_per_site

RDM_CLASSES = ("h", "v", "d", "nnn_d")
# energy pseudo-classes of the J_chi term (hamiltonian.Model): J_chi * mean chirality per triangle kind
TRIANGLE_CLASSES = {"tri_up": "up", "tri_down": "down"}


def ctm_env(psi, chi, corner_tol=1e-12, max_sweeps=200, truncation_f=None, return_info=False):
    """CTM environment (method '2x2', h/v moves) iterated to corner convergence (SPEC §4.3).

    ``truncation_f``: custom projector mask (e.g. ``yastn_compat.gap_safe_truncation``);
    ``return_info``: return (env, CTMRG_out) to see whether the corners converged.
    """
    env = fpeps.EnvCTM(psi, init="eye")
    info = env.iterate_(opts_svd={"D_total": chi}, moves="hv", method="2x2", max_sweeps=max_sweeps,
                        corner_tol=corner_tol, truncation_f=truncation_f)
    return (env, info) if return_info else env


def bond_rdm(psi, env, bond, cls):
    """Two-site rdm with legs (bond[0] pair, bond[1] pair) for an rdm-supported class."""
    s0, s1 = bond
    if cls == "h":
        return rdm1x2(s0, psi, env)[0]
    if cls == "v":
        return rdm2x1(s0, psi, env)[0]
    if cls == "d":  # s0 bottom-left, s1 = s0 + (-1, 1) top-right; anchor is the upper-left site
        return rdm2x2_anti_diagonal(Site(s1[0], s0[1]), psi, env)[0]
    if cls == "nnn_d":  # s0 upper-left, s1 = s0 + (1, 1)
        return rdm2x2_diagonal(s0, psi, env)[0]
    raise ValueError(f"no rdm for class {cls!r}")


def rdm_expectation(op2, rdm):
    """<O> of a two-site operator from a two-site rdm."""
    num = yastn.tensordot(op2, rdm, axes=((0, 1, 2, 3), (1, 0, 3, 2))).to_number()
    return num / yastn.trace(rdm, axes=((0, 2), (1, 3))).to_number()


def bbh_terms(ops, J, K):
    """[(coefficient, A, B)] with J S·S + K (S·S)^2 = sum coefficient A ⊗ B (single-site A, B).

    S·S = sum_a c_a X_a ⊗ Y_a with (c, X, Y) in {(1, Sz, Sz), (1/2, S+, S-), (1/2, S-, S+)}, so
    (S·S)^2 = sum_ab c_a c_b (X_a X_b) ⊗ (Y_a Y_b).
    """
    Sz, Sp, Sm = ops.sz(), ops.sp(), ops.sm()
    ss = [(1.0, Sz, Sz), (0.5, Sp, Sm), (0.5, Sm, Sp)]
    out = [(J * c, X, Y) for c, X, Y in ss] if J != 0 else []
    if K != 0:
        out += [(K * ca * cb, Xa @ Xb, Ya @ Yb) for ca, Xa, Ya in ss for cb, Xb, Yb in ss]
    return out


def bond_energy(psi, env, ops, bond, cls, J, K):
    """<J S·S + K (S·S)^2> on one bond."""
    if cls in RDM_CLASSES:
        return rdm_expectation(operators.h_bond(ops, J, K), bond_rdm(psi, env, bond, cls))
    terms = (operators.two_site_terms(ops, operators.h_bond(ops, J, K)) if operators.is_matrix_built(ops)
             else bbh_terms(ops, J, K))  # SymSpin1: S+ has no definite charge
    return sum(c * env.measure_nsite_exact(A, B, sites=list(bond)) for c, A, B in terms)


def triangle_chirality(env, ops, sites):
    """<S_0·(S_1 × S_2)> for the three sites of a triangle (all inside one 2x2 window), in the
    order given; complex in general (real part = the Hermitian expectation value)."""
    return sum(c * env.measure_2x2(A, B, C, sites=list(sites)) for c, A, B, C in operators.chirality_terms(ops))


def chirality(psi, env, ops):
    """Scalar chirality per triangle, sites counterclockwise (``lattice.triangles``):
    {'up': {anchor: chi}, 'down': {anchor: chi}} (real parts). None for operator sets without
    ``operators.chirality_terms`` (U1xU1, Z2xZ2). A product state of spin-coherent states gives
    n_0·(n_1 × n_2): 0 for collinear and coplanar (120°) states, +4/(3 sqrt3) on every triangle of
    the TETRA seed."""
    if operators.is_matrix_built(ops):
        return None
    return {kind: {s: float(np.real(triangle_chirality(env, ops, ts))) for s, ts in lattice.triangles(psi.geometry, kind)}
            for kind in ("up", "down")}


def chirality_summary(chi):
    """JSON-ready record of :func:`chirality`: per-triangle values keyed by str(anchor) and the
    means over the cell ('mean' over all triangles, 'mean_abs' of |chi|)."""
    if chi is None:
        return None
    vals = [v for kind in ("up", "down") for v in chi[kind].values()]
    return {"up": {str(tuple(s)): v for s, v in chi["up"].items()},
            "down": {str(tuple(s)): v for s, v in chi["down"].items()},
            "mean_up": float(np.mean(list(chi["up"].values()))), "mean_down": float(np.mean(list(chi["down"].values()))),
            "mean": float(np.mean(vals)), "mean_abs": float(np.mean(np.abs(vals))),
            "convention": "S_i.(S_j x S_k), sites counterclockwise; up (r,c),(r,c+1),(r+1,c); "
                          "down (r,c+1),(r+1,c+1),(r+1,c); plane: step (0,1) = (1,0), step (1,0) = (1/2,sqrt3/2)"}


def class_terms(geo, cls):
    """Bonds of a bond class, or (anchor, sites) triangles of a pseudo-class in TRIANGLE_CLASSES."""
    if cls in TRIANGLE_CLASSES:
        return lattice.triangles(geo, TRIANGLE_CLASSES[cls])
    return lattice.bonds(geo, cls)


def class_energies(psi, env, ops, model):
    """{class: mean bond energy} over the bonds of ``psi.geometry`` for every coupled class, plus
    'tri_up', 'tri_down' (J_chi times the mean chirality) when ``model.J_chi`` != 0.

    A class with no bonds on a finite patch (e.g. 'nnn_k2' on 2 rows) is left out.
    """
    out = {}
    for cls, (J, K) in model.couplings().items():
        bs = lattice.bonds(psi.geometry, cls)
        if not bs:
            continue
        out[cls] = sum(bond_energy(psi, env, ops, b, cls, J, K) for b in bs) / len(bs)
    if model.has_chi:
        for cls in TRIANGLE_CLASSES:
            ts = class_terms(psi.geometry, cls)
            if ts:
                out[cls] = model.J_chi * sum(triangle_chirality(env, ops, t) for _, t in ts) / len(ts)
    return out


def energy(psi, env, ops, model):
    """(E/site, {class: mean bond energy}); real parts.

    Each class mean is weighted by its bonds (triangles) per site. On the infinite lattice that
    weight is 1 (form (1) of the paper, :func:`hamiltonian.energy_per_site`); on a finite OBC patch
    it is len(bonds) / len(sites) < 1, so E/site = (sum of all bond energies) / (number of sites).
    """
    e = {c: float(np.real(v)) for c, v in class_energies(psi, env, ops, model).items()}
    n = len(psi.geometry.sites())
    w = {c: len(class_terms(psi.geometry, c)) / n for c in e}
    return energy_per_site({c: w[c] * v for c, v in e.items()}), e


def site_expectations(env, ops_dict):
    """{name: {site: <op>}} for single-site operators."""
    return {k: env.measure_1site(o) for k, o in ops_dict.items()}


def order_parameters(psi, env, ops):
    """{site: (m, |Q|)}: moment |<S>| and quadrupole norm |<Q>| per site (SPEC §2.2).

    In U1 only Sz and Q2 enter; the other components vanish by symmetry.
    """
    S = site_expectations(env, operators.spin_vector(ops))
    Q = site_expectations(env, operators.quadrupole(ops))
    return {s: (operators.vector_norm({k: v[s] for k, v in S.items()}),
                operators.vector_norm({k: v[s] for k, v in Q.items()})) for s in psi.geometry.sites()}
