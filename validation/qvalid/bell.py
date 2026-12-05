"""CGLMP Bell inequality for two three-level systems (Collins et al., PRL 88, 040404, 2002).

I_3 = P(A1=B1) + P(B1=A2+1) + P(A2=B2) + P(B2=A1)
    - P(A1=B1-1) - P(B1=A2) - P(A2=B2-1) - P(B2=A1-1)      (outcomes mod 3)

Local-realist bound 2; maximally entangled qutrits 2.8729; largest quantum value 2.9149
(Acin et al., PRA 65, 052325, 2002). Settings are projective measurements: the columns
of a 3x3 unitary U = exp(i H(p)), H Hermitian with 9 real parameters p.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


def herm(p: np.ndarray) -> np.ndarray:
    h = np.zeros((3, 3), complex)
    h[np.diag_indices(3)] = p[:3]
    iu = np.triu_indices(3, 1)
    h[iu] = p[3:6] + 1j * p[6:9]
    return h + np.triu(h, 1).conj().T


def unit(p: np.ndarray) -> np.ndarray:
    return expm(1j * herm(p))


def _tables() -> dict:
    s = {k: np.zeros((3, 3)) for k in [(0, 0), (0, 1), (1, 0), (1, 1)]}
    for i in range(3):
        for j in range(3):
            s[0, 0][i, j] += ((i - j) % 3 == 0) - ((i - j + 1) % 3 == 0)
            s[1, 0][i, j] += ((i + 1 - j) % 3 == 0) - ((i - j) % 3 == 0)
            s[1, 1][i, j] += ((i - j) % 3 == 0) - ((i - j + 1) % 3 == 0)
            s[0, 1][i, j] += ((i - j) % 3 == 0) - ((i - j - 1) % 3 == 0)
    return s


S = _tables()


def joint_probs(rho: np.ndarray, ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """P[i, j] = <a_i b_j| rho |a_i b_j>, a_i and b_j the columns of ua and ub."""
    r4 = rho.reshape(3, 3, 3, 3)
    return np.einsum("xi,yj,xyzw,zi,wj->ij", ua.conj(), ub.conj(), r4, ua, ub).real


def cglmp_from_probs(p: dict) -> float:
    """p[(a, b)] = 3x3 joint outcome probabilities for settings a, b."""
    return float(sum((S[a, b] * p[a, b]).sum() for a in range(2) for b in range(2)))


def cglmp(rho: np.ndarray, x: np.ndarray) -> float:
    u = [unit(x[9 * k:9 * k + 9]) for k in range(4)]
    return cglmp_from_probs({(a, b): joint_probs(rho, u[a], u[2 + b]) for a in range(2) for b in range(2)})


def bell_max(rho: np.ndarray, restarts: int = 4, seed: int = 0, warm=()) -> tuple[float, np.ndarray]:
    """Largest I_3 found over local projective measurements (multi-start L-BFGS-B).

    A numerical maximum: a value <= 2 means no violation was found, not a proof
    that none exists; repeat with more restarts for important cases.
    """
    rng = np.random.default_rng(seed)
    starts = list(warm) + [rng.normal(scale=2.0, size=36) for _ in range(restarts)]
    best, bx = -np.inf, None
    for x0 in starts:
        r = minimize(lambda x: -cglmp(rho, x), x0, method="L-BFGS-B", options={"maxiter": 300})
        if -r.fun > best:
            best, bx = -r.fun, r.x
    return float(best), bx


def schmidt_pair(psi: np.ndarray, r: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Agent k versus the rest of a pure R-agent state, as an equivalent two-qutrit state.

    The rest's support has dimension <= 3 (Schmidt rank), so the bipartition is a
    two-qutrit problem; a measurement on 'the rest' is then a joint measurement on
    all other agents.
    """
    t = np.moveaxis(psi.reshape((3,) * r), k, 0).reshape(3, -1)
    s = np.linalg.svd(t, compute_uv=False)
    v = np.zeros(9, complex)
    v[[0, 4, 8]] = s
    return np.outer(v, v.conj()), s


def max_entangled() -> np.ndarray:
    v = np.zeros(9, complex)
    v[[0, 4, 8]] = 1 / np.sqrt(3)
    return np.outer(v, v.conj())
