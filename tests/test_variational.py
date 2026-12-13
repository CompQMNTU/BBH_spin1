"""M4 AD driver (bbh_tri.variational, docs/ad_workflow.md).

Gradient gate (ad_workflow §5) on the hard case: a D = 3 state at theta = pi/4 whose CTM projector
SVDs keep an exactly degenerate pair (sigma_1 = sigma_2 ~ 2e-4 sigma_max, robust to 1e-2 noise on
the tensors). There:
- unrolled backpropagation through the CTM sweeps with kept-degenerate pairs zeroed
  (``kept_degenerate='zero'``) matches central finite differences to ~1e-8;
- fp_ctmrg's implicit fixed-point gradient is right on this state (3e-6) but was wrong by a factor
  ~10 on a fully converged D = 3 EnvBP state at the same theta (also with a kept degenerate pair;
  AD changed with corner_tol while FD did not), so the driver defaults to ad='unrolled';
- the default "warn" mode raises DegenerateSVDWarning (so the test exercises the degenerate path).
At D = 2 (no degeneracy) both AD modes agree with finite differences.
"""

import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yastn.tn.fpeps as fpeps

torch = pytest.importorskip("torch")

from bbh_tri import evolve, lattice, measure, operators, states, variational as var  # noqa: E402
from bbh_tri.hamiltonian import Model  # noqa: E402
from bbh_tri.yastn_compat import DegenerateSVDWarning, exact_svd_backward  # noqa: E402

pytestmark = pytest.mark.ad

THETA = np.pi / 4
ROOT = Path(__file__).resolve().parents[1]


def bp_state(D, seed=1, steps=40):
    """Short EnvBP run (tau = 0.1) from a random product state; numpy backend."""
    ops = operators.spin1("dense")
    psi = states.random_product_peps(lattice.geometry("sqrt3"), ops, seed=seed)
    evolve.evolve(psi, Model(THETA), ops, D, schedule=(0.1,), max_steps=steps)
    return psi


@pytest.fixture(scope="module")
def psi_d3():
    return bp_state(3)


def chain(psi, D, **kw):
    ops = var.torch_ops()
    return var.Chain(var.convert(psi, ops.config), Model(THETA), ops, chi=2 * D * D, **kw)


def directional(ch, kept_degenerate, eps=1e-5, seed=0):
    """(AD, central FD) derivative of the chain's loss along a fixed random direction."""
    with exact_svd_backward(kept_degenerate), warnings.catch_warnings():
        warnings.simplefilter("error", DegenerateSVDWarning)
        E, _ = ch.loss()
        E.backward()
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=g, dtype=p.dtype) for p in ch.params]
    ad = sum((p.grad * vi).sum() for p, vi in zip(ch.params, v)).item()
    x0 = [p.detach().clone() for p in ch.params]
    vals = []
    for sgn in (1, -1):
        with torch.no_grad():
            for p, q, vi in zip(ch.params, x0, v):
                p.copy_(q + sgn * eps * vi)
            vals.append(ch.loss()[0].item())
    with torch.no_grad():
        for p, q in zip(ch.params, x0):
            p.copy_(q)
    return ad, (vals[0] - vals[1]) / (2 * eps)


def test_convert_and_pad_keep_the_state():
    psi = bp_state(2, steps=20)
    ops = operators.spin1("dense")
    model = Model(THETA)
    E2 = measure.energy(psi, measure.ctm_env(psi, 8), ops, model)[0]
    back = var.convert(var.convert(psi, var.torch_ops().config), ops.config)
    assert measure.energy(back, measure.ctm_env(back, 8), ops, model)[0] == pytest.approx(E2, abs=1e-12)
    padded = var.pad(psi, 3, noise=0.0)
    assert {padded[s].get_shape()[:4] for s in padded.sites()} == {(3, 3, 3, 3)}
    assert measure.energy(padded, measure.ctm_env(padded, 8), ops, model)[0] == pytest.approx(E2, abs=1e-9)
    noisy = var.pad(psi, 3, noise=1e-3)
    assert measure.energy(noisy, measure.ctm_env(noisy, 8), ops, model)[0] == pytest.approx(E2, abs=1e-4)


def test_pad_keeps_complex_entries():
    psi = bp_state(2, steps=5)
    for s in psi.sites():
        psi[s] = 1j * psi[s]
    padded = var.pad(psi, 3, noise=0.0)
    for s in psi.sites():
        a, b = psi[s].to_numpy(), padded[s].to_numpy()
        assert np.array_equal(b[:2, :2, :2, :2], a) and not b[2:].any()


@pytest.mark.slow
@pytest.mark.parametrize("ad", ["unrolled", "fp"])
def test_gradient_matches_fd_without_degeneracy(ad):
    ad_val, fd = directional(chain(bp_state(2, steps=20), 2, ad=ad), "warn")
    assert ad_val == pytest.approx(fd, rel=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("cell,ad,theta_ev", [(("sqrt3", None), "unrolled", THETA), (("sqrt3", None), "fp", THETA),
                                              (("patch", (2, 2)), "unrolled", 0.1), (("patch", (3, 3)), "unrolled", 0.1)],
                         ids=["sqrt3-unrolled", "sqrt3-fp", "2x2-unrolled", "3x3-unrolled"])
def test_gradient_matches_fd_with_nnn(cell, ad, theta_ev):
    """M5: the AD gradient through the NNN classes, including the knight windows
    (measure_nsite_exact), matches finite differences. NN-evolved D = 2 states (theta_ev; at
    0.1 the sqrt3 state keeps a degenerate pair, so it uses pi/4); the loss needs no NNN gates,
    so the sqrt3 cell works. fp is refused on patch cells (test_fp_refused_on_patch_cells)."""
    ops = operators.spin1("dense")
    psi = states.random_product_peps(lattice.geometry(*cell), ops, seed=1)
    evolve.evolve(psi, Model(theta_ev), ops, 2, schedule=(0.1,), max_steps=20)
    tops = var.torch_ops()
    ch = var.Chain(var.convert(psi, tops.config), Model(0.1, J2=0.3, K2=-0.2), tops, chi=8, ad=ad)
    ad_val, fd = directional(ch, "zero")
    assert ad_val == pytest.approx(fd, rel=1e-5)


def test_fp_refused_on_patch_cells():
    ops = operators.spin1("dense")
    psi = states.random_product_peps(lattice.geometry("patch", (3, 3)), ops, seed=1)
    tops = var.torch_ops()
    with pytest.raises(ValueError, match="patch cells"):
        var.Chain(var.convert(psi, tops.config), Model(0.1), tops, chi=8, ad="fp")


@pytest.mark.parametrize("cell", [("patch", (2, 2)), ("patch", (2, 3)), ("patch", (3, 3))], ids=str)
def test_fp_energy_matches_unrolled_on_patch_cells(cell):
    """fp_ctmrg round-trips its environment through TriangularLattice.to_dict; upstream that drops
    the patch geometry (wrong energy on (3, 3), crash on (2, 2)), yastn_compat's to_dict keeps it.
    The fp forward is then right; its gradient is not (canary test_fp_ctmrg_gradient_wrong_on_patch_cells)."""
    ops = operators.spin1("dense")
    psi = states.random_product_peps(lattice.geometry(*cell), ops, seed=1)
    evolve.evolve(psi, Model(0.1), ops, 2, schedule=(0.1,), max_steps=10)
    tops = var.torch_ops()
    E = {}
    for ad in ("unrolled", "fp"):
        ch = var.Chain(var.convert(psi, tops.config), Model(0.1, J2=0.3), tops, chi=8)
        ch.ad = ad  # past Chain's refusal of fp on patch cells: only the forward is compared here
        with exact_svd_backward("zero"), torch.no_grad():
            E[ad] = float(ch.loss()[0])
    assert E["fp"] == pytest.approx(E["unrolled"], abs=1e-12)


@pytest.mark.slow
def test_degenerate_state_warns_by_default(psi_d3):
    with pytest.raises(DegenerateSVDWarning):
        directional(chain(psi_d3, 3), "warn")


@pytest.mark.slow
def test_unrolled_gradient_matches_fd_with_kept_degenerate_pair(psi_d3):
    ad_val, fd = directional(chain(psi_d3, 3, ad="unrolled"), "zero")
    assert ad_val == pytest.approx(fd, rel=1e-6)


@pytest.mark.slow
def test_fp_chain_cuts_with_its_gap_safe_mask_in_the_backward(psi_d3):
    """ad='fp' hands Chain's gap-safe mask to fp_ctmrg, which applies it in the backward
    fixed-point iteration too (issue #22: a plain cut there split a near-degenerate pair)."""
    ch = chain(psi_d3, 3, ad="fp")
    mask, phase, calls = ch.truncation_f, ["forward"], []

    def spy(S):
        calls.append(phase[0])
        return mask(S)
    ch.truncation_f = spy
    with exact_svd_backward("zero"), warnings.catch_warnings():
        warnings.simplefilter("error", DegenerateSVDWarning)
        E, _ = ch.loss()
        phase[0] = "backward"
        E.backward()
    assert "forward" in calls and "backward" in calls
    ch.truncation_f = mask
    for p in ch.params:
        p.grad = None
    ad_val, fd = directional(ch, "zero")
    assert ad_val == pytest.approx(fd, rel=1e-5)


def test_fd_check_catches_component_orthogonal_to_the_gradient():
    """Codex counterexample (PR #8): L = eps R[0,0] + R[1,2] + R[2,1] of the reconstruction of
    A = diag(1, 1e-4, 1e-4). The zero mode keeps only eps along A[0,0] and drops the O(1)
    off-diagonal part. The check along the gradient alone passes; random directions fail it."""
    import yastn
    cfg = yastn.make_config(backend="torch", default_dtype="float64")
    A = torch.diag(torch.tensor([1.0, 1e-4, 1e-4], dtype=torch.float64)).requires_grad_()

    def L():
        T = yastn.Tensor(config=cfg, s=(1, -1))
        T.set_block(val=A, Ds=(3, 3))
        U, S, V = yastn.linalg.svd(T, axes=(0, 1))
        R = (U @ S @ V).to_dense()
        return 1e-3 * R[0, 0] + R[1, 2] + R[2, 1]

    with exact_svd_backward("zero"):
        L().backward()
    assert var.fd_check(lambda: L().item(), [A], [A.grad], n_random=0)[0]  # the blind spot
    ok, checks, tol = var.fd_check(lambda: L().item(), [A], [A.grad], n_random=2)
    assert not ok


def test_fd_check_zero_gradient_and_failing_loss():
    """A zero gradient keeps only the random directions (no NaN direction); a loss that raises at a
    trial point leaves the parameters where they were."""
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    ok, checks, _ = var.fd_check(lambda: float((x ** 2).sum()), [x], [torch.zeros(2, dtype=torch.float64)])
    assert len(checks) == 2 and not ok  # true gradient (2, 4) is nonzero: caught by random directions

    def boom():
        raise RuntimeError("no fixed point")
    with pytest.raises(RuntimeError):
        var.fd_check(boom, [x], [torch.ones(2, dtype=torch.float64)])
    assert torch.equal(x, torch.tensor([1.0, 2.0], dtype=torch.float64))


def _jump_loss(x, delta, J=1e-5):
    """x^2/2 plus a jump J where x[0] crosses x0[0] + delta; signature: which side of the cut."""
    c = 1.0 + delta
    return lambda: (float((x ** 2).sum() / 2 + J * (x[0] > c)), bool(x[0] > c))


def test_fd_check_skips_a_cut_change_inside_the_stencil():
    """Issue #26: a loss jump inside the stencil (gap-safe cut changing) is a fake slope J / 2 eps.
    Along g = x0 = (1, 1, 1, 1): eps = 2e-4 moves x[0] by 1e-4, past the cut 5e-5 away; at eps / 4
    it does not, and the difference is the true derivative."""
    x = torch.ones(4, dtype=torch.float64)
    g = [x.clone()]
    float_loss = lambda: _jump_loss(x, 5e-5)()[0]
    ok, checks, _ = var.fd_check(float_loss, [x], g, n_random=0)
    assert not ok and checks[0][1] == pytest.approx(2 + 1e-5 / 4e-4)  # without signatures: the old failure
    ok, checks, _ = var.fd_check(_jump_loss(x, 5e-5), [x], g, n_random=0)
    assert ok and checks[0][1] == pytest.approx(2.0, abs=1e-8)
    ok, _, _ = var.fd_check(_jump_loss(x, 5e-5), [x], [2 * x], n_random=0)  # a wrong gradient still fails
    assert not ok
    assert torch.equal(x, torch.ones(4, dtype=torch.float64))


def test_fd_check_direction_straddling_the_cut_at_every_step_is_inconclusive():
    """A cut 1e-9 away is crossed at eps / 16 too: FD None, and with nothing conclusive the check
    fails. A direction that never meets the cut (here along x[1]) stays conclusive and decides."""
    x = torch.ones(4, dtype=torch.float64)
    ok, checks, _ = var.fd_check(_jump_loss(x, 1e-9), [x], [x.clone()], n_random=0)
    assert not ok and checks == [(pytest.approx(2.0), None)]
    c = 1.0 + 1e-9
    loss = lambda: (float(x[1] ** 2 / 2 + 1e-5 * (x[0] > c)), bool(x[0] > c))
    g = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    ok, checks, _ = var.fd_check(loss, [x], [g], n_random=0)  # direction x[1]: x[0] fixed, conclusive
    assert ok and checks[0][1] == pytest.approx(1.0, abs=1e-8)


def test_fd_check_fails_a_nan_difference():
    """A stencil loss that returns NaN without raising gives FD NaN: a failure, not a pass
    (NaN compares false, so the gate must test acceptance, not rejection)."""
    x = torch.ones(4, dtype=torch.float64)
    nan_side = lambda: float("nan") if x[0] > 1 else float((x ** 2).sum() / 2)
    ok, checks, _ = var.fd_check(nan_side, [x], [x.clone()], n_random=0)
    assert not ok and math.isnan(checks[0][1])
    ok, _, _ = var.fd_check(lambda: (nan_side(), 0), [x], [x.clone()], n_random=0)  # same cut: conclusive NaN
    assert not ok


def test_chain_check_gradient_compares_cuts():
    """Chain's FD loss returns the cut signature of its environment: the same parameters give the
    same signature, another chi another one; check_gradient passes with every direction conclusive."""
    ch = chain(bp_state(2, steps=5), 2)
    ch.loss()
    sig = var.cut_signature(ch.last_env)
    ch.loss()
    assert var.cut_signature(ch.last_env) == sig
    assert var.cut_signature(measure.ctm_env(ch.numpy_peps(), 3)) != var.cut_signature(measure.ctm_env(ch.numpy_peps(), 8))
    with exact_svd_backward("zero"):
        E, _ = ch.loss()
        E.backward()
    ch._last = (E.item(), {}, [p.detach().clone() for p in ch.params], [p.grad.clone() for p in ch.params], False)
    ok, checks, _ = ch.check_gradient()
    assert ok and all(fd is not None for _, fd in checks)


def _fake_run_chain(monkeypatch, results):
    """Chain whose steps always look converged with a zeroed, unchecked gradient; check_gradient
    returns the given pass/fail sequence."""
    ch = chain(bp_state(2, steps=5), 2)
    calls, perturbs = [], []

    def fake_step():
        e = {"step": len(ch.history) + 1, "energy": 1.0, "grad_norm": 0.0, "zeroed_pairs": 0, "zeroed_grad": True}
        ch.history.append(e)
        return e
    monkeypatch.setattr(ch, "step", fake_step)
    monkeypatch.setattr(ch, "check_gradient", lambda seed: (calls.append(seed), (results[len(calls) - 1], [(0.0, 1.0)], 0.0))[1])
    monkeypatch.setattr(ch, "perturb", lambda seed=None: perturbs.append(seed))
    return ch, calls, perturbs


def test_run_fd_checks_a_zeroed_gradient_before_stopping(monkeypatch):
    """The final gate runs even when the step zeroed nothing itself (reused cached gradient,
    zeroed_grad provenance); a rejected step is rolled back, so it does not use up max_steps."""
    ch, calls, perturbs = _fake_run_chain(monkeypatch, [False, True])
    assert ch.run(max_steps=1) == "grad"
    assert len(calls) == 2 and len(perturbs) == 1
    assert len(ch.history) == 1 and "fd_check" in ch.history[-1]


def test_run_retries_a_failed_svd(monkeypatch):
    """LAPACK's SVD can fail to converge on an ill-conditioned matrix (theta = 0, dense D = 4: inside
    the FD check's loss evaluations); like a non-converged CTM, that fails the step and is retried."""
    def svd_failure():
        return torch.linalg.LinAlgError("linalg.svd: The algorithm failed to converge")

    ch, calls, perturbs = _fake_run_chain(monkeypatch, [True])
    real_step, raised = ch.step, []

    def flaky_step():
        if not raised:
            raised.append(1)
            raise svd_failure()
        return real_step()
    monkeypatch.setattr(ch, "step", flaky_step)
    assert ch.run(max_steps=1) == "grad"
    assert len(raised) == 1 and len(perturbs) == 1 and len(ch.history) == 1

    def failing_check(seed):  # in the final gate: counts as a failed check, the step is rejected
        calls.append(seed)
        if len(calls) == 2:
            raise svd_failure()
        return True, [(0.0, 1.0)], 0.0
    ch, calls, perturbs = _fake_run_chain(monkeypatch, [])
    calls.append(None)
    monkeypatch.setattr(ch, "check_gradient", failing_check)
    assert ch.run(max_steps=1) == "grad"
    assert len(calls) == 3 and len(perturbs) == 1 and len(ch.history) == 1


def test_run_raises_after_repeated_final_check_failures(monkeypatch):
    ch, calls, _ = _fake_run_chain(monkeypatch, [False] * 10)
    with pytest.raises(DegenerateSVDWarning, match="final gradient"):
        ch.run(max_steps=10, max_failures=3)
    assert len(calls) == 4 and ch.history == []


def test_chain_start_is_independent_of_tensor_scale():
    psi = bp_state(2, steps=5)
    big = fpeps.Peps(psi.geometry, tensors={s: 1e3 * psi[s] for s in psi.sites()})
    a, b = chain(psi, 2), chain(big, 2)
    assert all(torch.allclose(p, q, rtol=1e-12, atol=0) for p, q in zip(a.params, b.params))


@pytest.mark.slow
def test_chain_fd_checks_gradient_after_zeroing(psi_d3, monkeypatch):
    """A step that zeroes a degenerate pair triggers check_gradient; a mismatch fails the step."""
    ch = chain(psi_d3, 3)
    entry = ch.step()
    assert entry["zeroed_pairs"] > 0
    assert len(entry["fd_check"]) == 3  # gradient + 2 random directions
    ch2 = chain(psi_d3, 3)
    monkeypatch.setattr(ch2, "check_gradient", lambda seed: (False, [(1.0, 2.0)], 0.0))
    with pytest.raises(DegenerateSVDWarning, match="FD check"):
        ch2.step()


@pytest.mark.slow
def test_chain_lowers_energy_and_resumes_deterministically(tmp_path):
    psi = bp_state(2, steps=20)
    ck = tmp_path / "chain.pt"
    ch = chain(psi, 2, checkpoint=str(ck))
    E0 = ch.loss()[0].item()
    for _ in range(3):
        ch.step()
    assert ch.history[-1]["energy"] < E0
    resumed = chain(psi, 2).load(str(ck))
    a, b = ch.step(), resumed.step()
    assert a["energy"] == b["energy"]
    assert all(torch.equal(p, q) for p, q in zip(ch.params, resumed.params))
    with pytest.raises(ValueError, match="checkpoint"):  # other chi
        var.Chain(var.convert(psi, var.torch_ops().config), Model(THETA), var.torch_ops(), chi=9).load(str(ck))
    with pytest.raises(ValueError, match="checkpoint"):  # other optimizer settings (reset by perturb)
        chain(psi, 2, lr=0.5).load(str(ck))
    with pytest.raises(ValueError, match="checkpoint"):  # other dtype
        cpsi = fpeps.Peps(psi.geometry, tensors={s: psi[s].to(dtype="complex128") for s in psi.sites()})
        cops = var.torch_ops(dtype="complex128")
        var.Chain(var.convert(cpsi, cops.config), Model(THETA), cops, chi=8).load(str(ck))
    with pytest.raises(ValueError, match="checkpoint"):  # other theta
        var.Chain(var.convert(psi, var.torch_ops().config), Model(0.3), var.torch_ops(), chi=8).load(str(ck))
    cell = fpeps.TriangularLattice(dims=(1, 3), full_patch=True)  # same tensor shapes, other unit cell
    other = fpeps.Peps(cell, tensors={s: psi[s] for s in cell.sites()})
    with pytest.raises(ValueError, match="checkpoint"):
        var.Chain(var.convert(other, var.torch_ops().config), Model(THETA), var.torch_ops(), chi=8).load(str(ck))


def test_chain_records_sweeps_and_resumes_with_other_max_sweeps(tmp_path):
    """max_sweeps bounds the unrolled-AD memory, not the fixed point: a checkpoint resumes with any value."""
    from yastn.tn.fpeps.envs.fixed_pt import NoFixedPointError
    psi = bp_state(2, steps=20)
    ck = tmp_path / "chain.pt"
    ch = chain(psi, 2, checkpoint=str(ck))
    e = ch.step()
    assert len(e["ctm_sweeps"]) == e["evals"] and all(0 < s < 500 for s in e["ctm_sweeps"])
    capped = chain(psi, 2, max_sweeps=1).load(str(ck))
    assert capped.history == ch.history
    with pytest.raises(NoFixedPointError):  # one sweep cannot converge the CTM
        capped.loss()
    assert capped.sweeps == [1]
    old = torch.load(ck, weights_only=False)  # checkpoints written while max_sweeps was in the meta
    old["meta"]["ctm"] = old["meta"]["ctm"].replace("'corner_tol': 1e-09, ", "'corner_tol': 1e-09, 'max_sweeps': 500, ")
    assert "'max_sweeps': 500" in old["meta"]["ctm"]
    torch.save(old, ck)
    assert chain(psi, 2, max_sweeps=50).load(str(ck)).history == ch.history


@pytest.mark.slow
def test_validate_reports_energy_per_chi():
    psi = bp_state(2, steps=20)
    out = var.validate(psi, Model(THETA), [8, 4])
    assert set(out["energies"]) == {4, 8}
    nn = [out["class_energies"][8][c] for c in ("h", "v", "d")]
    assert out["c3_spread"] == max(nn) - min(nn)  # diagnostics at the largest chi, not the last given
    assert abs(out["energies"][8] - out["energies"][4]) < 1e-2
    assert out["c3_spread"] >= 0 and len(out["order"]) == 3


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (uv sync --extra cuda)")


@pytest.mark.gpu
@gpu
def test_chain_on_cuda_matches_cpu_and_resumes_a_cpu_checkpoint(tmp_path):
    """A chain whose config has default_device='cuda' keeps every tensor on the GPU (step, FD check,
    perturb, load of a CPU checkpoint) and reproduces the CPU chain to roundoff; random directions
    and perturbations come from the same CPU generator on both devices."""
    psi = bp_state(2, steps=20)
    ck = tmp_path / "chain.pt"
    cpu = chain(psi, 2, checkpoint=str(ck))
    cpu.step()
    gops = var.torch_ops(device="cuda")
    dev = var.Chain(var.convert(psi, gops.config), Model(THETA), gops, chi=8).load(str(ck))
    assert all(p.is_cuda for p in dev.params)
    a, b = cpu.step(), dev.step()
    assert abs(a["energy"] - b["energy"]) < 1e-12
    assert all(p.is_cuda for p in dev.params)
    assert all(torch.allclose(p, q.cpu(), rtol=1e-8, atol=1e-12) for p, q in zip(cpu.params, dev.params))
    ok_c, checks_c, _ = cpu.check_gradient(seed=5)
    ok_d, checks_d, _ = dev.check_gradient(seed=5)
    assert ok_c and ok_d
    assert np.allclose(checks_c, checks_d, rtol=1e-6, atol=1e-12)
    cpu.perturb(seed=7)
    dev.perturb(seed=7)
    assert all(p.is_cuda for p in dev.params)
    assert all(torch.allclose(p, q.cpu(), rtol=1e-8, atol=1e-12) for p, q in zip(cpu.params, dev.params))
    assert dev.numpy_peps()[dev.sites[0]].config.backend.BACKEND_ID == "np"
    # a GPU checkpoint resumes where CUDA is absent (e.g. to validate on a CPU node)
    gck = tmp_path / "gpu.pt"
    dev.save(str(gck))
    code = (f"import torch; import tests.test_variational as t; assert not torch.cuda.is_available(); "
            f"c = t.chain(t.bp_state(2, steps=20), 2).load({str(gck)!r}); "
            f"assert all(p.device.type == 'cpu' for p in c.params); c.step()")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]


@pytest.mark.slow
def test_line_scan_fd_checks_a_zeroed_gradient(psi_d3):
    """The D = 3 state keeps a degenerate CTM pair; the line scan zeroes it in the gradient and must
    FD-check that gradient before scanning along it (the zero mode has no error bound)."""
    out = var.line_scan(chain(psi_d3, 3), steps=(1e-4,))
    assert "fd_check" in out and len(out["fd_check"]) == 3
    assert out["scan"][0]["dE"] < 0


def test_ad_tail_gradient_converges_to_the_unrolled_one():
    """ad_tail=k: CTM converged without the graph, then backpropagation through k sweeps only. Same
    loss as full unrolling (both at the fixed point); the gradient error falls with k, and at k = 12
    it agrees with the full one to < 1e-8. (2, 2), complex, K != 0 (knight windows)."""
    from bbh_tri import runs
    model = Model(0.194 * np.pi, J2=0.2)
    psi = runs.seed_state("STRIPE", 2, model.theta, cell="patch", cell_dims=[2, 2], noise=0.3, complex_=True)
    ops = var.torch_ops(dtype="complex128")

    def grad(**kw):
        ch = var.Chain(var.convert(psi, ops.config), model, ops, 8, **kw)
        with exact_svd_backward(ch.kept_degenerate):
            E, _ = ch.loss()
            E.backward()
        return ch, float(E), torch.cat([p.grad.flatten() for p in ch.params])

    _, E_full, g_full = grad()
    errs = {}
    for k in (2, 6, 12):
        ch, E, g = grad(ad_tail=k)
        assert E == pytest.approx(E_full, abs=1e-8)
        assert len(ch.sweeps) == 1 and ch.sweeps[0] <= ch.ctm_fwd["max_sweeps"]
        errs[k] = float((g - g_full).norm() / g_full.norm())
    # job 521366: {2: 4.5e-3, 6: 3.7e-6, 12: 1.1e-10}, i.e. ~10x per sweep on this state
    assert errs[2] > errs[6] > errs[12] and errs[6] < 1e-4 and errs[12] < 1e-8, errs
    with exact_svd_backward(ch.kept_degenerate):
        ch._closure()  # stores the gradient that check_gradient compares, as step() does
    ok, checks, tol = ch.check_gradient()
    assert ok, (checks, tol)
    assert runs.VARIATIONAL["ad_tail"] is None  # opt-in; default unchanged


def test_ad_tail_refused_with_fp_or_below_one():
    psi = bp_state(2, steps=5)
    for kw in ({"ad": "fp", "ad_tail": 5}, {"ad_tail": 0}):
        with pytest.raises(ValueError, match="ad_tail"):
            chain(psi, 2, **kw)


def test_ad_tail_step_fd_checks_the_gradient():
    """step() FD-checks an ad_tail gradient on the first step (as for zeroed pairs)."""
    ch = chain(bp_state(2, steps=20), 2, ad_tail=10)
    e = ch.step()
    assert "fd_check" in e and len(e["ctm_sweeps"]) == e["evals"]


def test_ad_tail_resume_fd_checks_the_first_step(tmp_path):
    """Switching ad_tail on (or changing it) at a resume drops the L-BFGS history and FD-checks the
    next step, even if the checkpoint's last check is recent; the same ad_tail keeps both."""
    psi = bp_state(2, steps=20)
    ck = str(tmp_path / "chain.pt")
    plain = chain(psi, 2, checkpoint=ck, fd_check_every=10)
    plain.step()
    plain._last_fd_step = 1  # as if step 1 had been checked
    plain.save(ck)
    tail = chain(psi, 2, ad_tail=10, checkpoint=ck, fd_check_every=10).load(ck)
    assert not tail.optimizer.state_dict()["state"]  # L-BFGS history of the other gradient dropped
    assert "fd_check" in tail.step()
    same = chain(psi, 2, ad_tail=10, fd_check_every=10).load(ck)
    assert same.optimizer.state_dict()["state"]  # same gradient: history kept
    assert "fd_check" not in same.step()

