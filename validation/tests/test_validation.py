"""Reference checks for the validation package.  Run:  python -m pytest -q tests"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from qvalid import bell  # noqa: E402
from qvalid import hs_entanglement as hs  # noqa: E402


def test_cglmp_known_values():
    v, _ = bell.bell_max(bell.max_entangled(), restarts=8, seed=1)
    assert v == pytest.approx(2.8729, abs=2e-4)          # Collins et al. 2002
    g = (np.sqrt(11) - np.sqrt(3)) / 2
    psi = np.zeros(9, complex)
    psi[[0, 4, 8]] = [1, g, 1]
    psi /= np.linalg.norm(psi)
    v, _ = bell.bell_max(np.outer(psi, psi.conj()), restarts=8, seed=1)
    assert v == pytest.approx(2.9149, abs=2e-4)          # Acin et al. 2002


def test_cglmp_classical_bound_for_product_states():
    rng = np.random.default_rng(0)
    for _ in range(3):
        a = rng.normal(size=3) + 1j * rng.normal(size=3)
        b = rng.normal(size=3) + 1j * rng.normal(size=3)
        p = np.kron(np.outer(a, a.conj()), np.outer(b, b.conj()))
        p /= np.trace(p)
        assert bell.bell_max(p, restarts=4, seed=2)[0] <= 2 + 1e-8


def test_hilbert_schmidt_identities():
    ids = hs.identity_checks()
    assert ids["identity_err"] < 1e-12 and ids["group_err"] < 1e-12 and ids["fierz_err"] < 1e-12


def test_schmidt_pair_reproduces_reduced_purity():
    psi = np.random.default_rng(3).normal(size=27) + 0j
    psi /= np.linalg.norm(psi)
    rho2, s = bell.schmidt_pair(psi, 3, 1)
    rho_k = hs.marginal(psi, 3, (1,))
    assert np.sum(s**4) == pytest.approx(np.trace(rho_k @ rho_k).real, abs=1e-12)


def test_strang_is_unitary_and_close_to_exact():
    from integrator_compare import strang
    from scipy.sparse.linalg import expm_multiply
    r, t = 4, 2000.0
    psi0 = hs.initial_state(r)
    exact = expm_multiply(-1j * hs.joint_hamiltonian(r) * t, psi0)
    p = strang(r, psi0.copy(), t / 200, 200)
    assert abs(np.linalg.norm(p) - 1) < 1e-12
    assert abs(np.vdot(exact, p)) == pytest.approx(1.0, abs=1e-8)


def test_mean_field_motion_never_violates():
    """Mean-field outcomes are deterministic given each agent's own setting: I_3 <= 2."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        pm = {}
        outs = rng.integers(0, 3, size=4)
        for a, b in itertools.product(range(2), range(2)):
            m = np.zeros((3, 3))
            m[outs[a], outs[2 + b]] = 1
            pm[a, b] = m
        assert bell.cglmp_from_probs(pm) <= 2 + 1e-12
